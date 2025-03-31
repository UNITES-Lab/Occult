import math
import torch
import triton
import triton.language as tl

def assert_is_tensor(x, ndim):
    if x.ndim != ndim:
        raise ValueError(f'Expected {ndim}-tensor but got {x.ndim}-tensor')


def assert_is_matrix(x):
    assert_is_tensor(x, 2)


def assert_is_vector(x):
    if x.ndim != 1:
        raise ValueError(f'Expected 1-tensor but got {x.ndim}-tensor')


def assert_equal(a, b):
    if a != b:
        raise ValueError(f'Expected dimensions to be equal but got {a} and {b}.',)


@triton.autotune(
    configs=[
        triton.Config({'BLOCK_SIZE_T': 64, 'BLOCK_SIZE_D': 256}, num_stages=1, num_warps=8),
    ],
    key=['NUM_FEATURES'],
)
@triton.jit
def merge_with_sum_kernel(
    tokens_sfd, 
    tokens_epd, 
    re_idx_mat,
    tokens_sfd_stride_0,
    tokens_sfd_stride_1,
    tokens_epd_stride_0,
    tokens_epd_stride_1,
    re_idx_mat_stride_0,
    re_idx_mat_stride_1,
    NUM_SFD_TOKENS,
    NUM_FEATURES,
    NUM_CASES,
    NUM_CASES_EPD: tl.constexpr,
    BLOCK_SIZE_T: tl.constexpr,
    BLOCK_SIZE_D: tl.constexpr
):
    pid = tl.program_id(axis=0)
    num_pid_feat = tl.cdiv(NUM_FEATURES, BLOCK_SIZE_D)
    pid_sfd_tok  = pid  // num_pid_feat
    pid_feat_idx = pid  %  num_pid_feat

    offs_feat = (pid_feat_idx * BLOCK_SIZE_D + tl.arange(0, BLOCK_SIZE_D))
    offs_sfd_tok = (pid_sfd_tok * BLOCK_SIZE_T + tl.arange(0, BLOCK_SIZE_T))
    offs_cases = tl.arange(0, NUM_CASES_EPD)
    mask_tok = (offs_sfd_tok[:, None] < NUM_SFD_TOKENS) & (offs_cases[None, :] < NUM_CASES)

    toks_epd_indices = tl.load(re_idx_mat + offs_sfd_tok[:, None] * re_idx_mat_stride_0 + offs_cases[None, :] * re_idx_mat_stride_1, mask=mask_tok, other=-1)

    mask_full = (toks_epd_indices[:, :, None] >= 0) & (offs_feat[None, None, :] < NUM_FEATURES)
    tok_vals = tl.load(tokens_epd + toks_epd_indices[:, :, None] * tokens_epd_stride_0 + offs_feat[None, None, :] * tokens_epd_stride_1, mask=mask_full, other=0.0)

    cum_mask = tl.where(toks_epd_indices[:, :] >= 0, 1, 0).to(tokens_epd.dtype.element_ty)
    tok_vals = cum_mask[:, :, None] * tok_vals

    tok_vals = tl.sum(tok_vals, axis=1, keep_dims=False)
    mask_write = (offs_sfd_tok[:, None] < NUM_SFD_TOKENS) & (offs_feat[None, :] < NUM_FEATURES)

    tl.store(tokens_sfd + offs_sfd_tok[:, None] * tokens_sfd_stride_0 + offs_feat[None, :] * tokens_sfd_stride_1, tok_vals, mask=mask_write)


def merge_with_sum(tokens_sfd, tokens_epd, re_idx_mat):
    assert_is_matrix(tokens_sfd)
    assert_is_matrix(tokens_epd)
    assert_is_matrix(re_idx_mat)

    num_sfd_tokens = tokens_sfd.shape[0]
    num_features = tokens_epd.shape[1]
    num_cases = re_idx_mat.shape[1]
    num_cases_epd = max(16, 2 ** math.ceil(math.log2(num_cases)))

    grid = lambda META: (triton.cdiv(num_sfd_tokens, META['BLOCK_SIZE_T']) * triton.cdiv(num_features, META['BLOCK_SIZE_D']), )

    merge_with_sum_kernel[grid](
        tokens_sfd, 
        tokens_epd, 
        re_idx_mat,
        tokens_sfd.stride(0),
        tokens_sfd.stride(1),
        tokens_epd.stride(0),
        tokens_epd.stride(1),
        re_idx_mat.stride(0),
        re_idx_mat.stride(1),
        NUM_SFD_TOKENS = num_sfd_tokens,
        NUM_FEATURES = num_features,
        NUM_CASES = num_cases,
        NUM_CASES_EPD = num_cases_epd
    )


@triton.autotune(
    configs=[
        triton.Config({'BLOCK_SIZE': 1024}, num_stages=1, num_warps=8),
    ],
    key=['NUM_FEATURES'],
)
@triton.jit
def fused_pre_dispatch_assign_r_kernel(
    x_sfd, 
    te_sfd, 
    ew_sfd, 
    x, 
    te, 
    ew, 
    re_idx_mat,
    x_sfd_stride_0, 
    x_sfd_stride_1, 
    te_sfd_stride_0,
    te_sfd_stride_1,
    ew_sfd_stride_0,
    ew_sfd_stride_1,
    x_stride_0, 
    x_stride_1,
    te_stride_0,
    te_stride_1,
    ew_stride_0,
    ew_stride_1,
    re_idx_mat_stride_0,
    re_idx_mat_stride_1,
    TOP_K,
    NUM_FEATURES,
    NUM_CASES,
    NUM_CASES_EPD: tl.constexpr,
    BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(axis=0)
    num_pid_feat = tl.cdiv(NUM_FEATURES, BLOCK_SIZE) + 2 * tl.cdiv(TOP_K, BLOCK_SIZE)
    pid_orig_tok = pid  // num_pid_feat
    pid_feat_idx = pid  %  num_pid_feat

    offs_tok_epd = tl.arange(0, NUM_CASES_EPD)
    mask_tok_epd = (offs_tok_epd[:] < NUM_CASES)
    toks_sfd_indices = tl.load(re_idx_mat + pid_orig_tok * re_idx_mat_stride_0 + offs_tok_epd[:] * re_idx_mat_stride_1, mask=mask_tok_epd, other=-1)
    mask_idx = tl.where(toks_sfd_indices[:] >= 0, 1, 0)

    if (pid_feat_idx < tl.cdiv(NUM_FEATURES, BLOCK_SIZE)):
        offs_feat = (pid_feat_idx * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE))

        orig_x = tl.load(x + pid_orig_tok * x_stride_0 + offs_feat[:] * x_stride_1, mask=offs_feat[:] < NUM_FEATURES, other=0.0)
        orig_x = tl.broadcast_to(tl.reshape(orig_x, (1, BLOCK_SIZE)), (NUM_CASES_EPD, BLOCK_SIZE))

        orig_x = mask_idx.to(x.dtype.element_ty)[:, None] * orig_x
        mask_write = (toks_sfd_indices[:, None] >= 0) & (offs_feat[None, :] < NUM_FEATURES)

        tl.store(x_sfd + toks_sfd_indices[:, None] * x_sfd_stride_0 + offs_feat[None, :] * x_sfd_stride_1, orig_x, mask=mask_write)
    elif (pid_feat_idx < tl.cdiv(NUM_FEATURES, BLOCK_SIZE) + tl.cdiv(TOP_K, BLOCK_SIZE)):
        offs_feat = ((pid_feat_idx - tl.cdiv(NUM_FEATURES, BLOCK_SIZE)) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE))

        orig_te = tl.load(te + pid_orig_tok * te_stride_0 + offs_feat[:] * te_stride_1, mask=offs_feat[:] < TOP_K, other=0)
        orig_te = tl.broadcast_to(tl.reshape(orig_te, (1, BLOCK_SIZE)), (NUM_CASES_EPD, BLOCK_SIZE))

        orig_te = mask_idx.to(te.dtype.element_ty)[:, None] * orig_te
        mask_write = (toks_sfd_indices[:, None] >= 0) & (offs_feat[None, :] < TOP_K)

        tl.store(te_sfd + toks_sfd_indices[:, None] * te_sfd_stride_0 + offs_feat[None, :] * te_sfd_stride_1, orig_te, mask=mask_write)
    else:
        offs_feat = ((pid_feat_idx - tl.cdiv(NUM_FEATURES, BLOCK_SIZE) - tl.cdiv(TOP_K, BLOCK_SIZE)) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE))

        orig_ew = tl.load(ew + pid_orig_tok * ew_stride_0 + offs_feat[:] * ew_stride_1, mask=offs_feat[:] < TOP_K, other=0)
        orig_ew = tl.broadcast_to(tl.reshape(orig_ew, (1, BLOCK_SIZE)), (NUM_CASES_EPD, BLOCK_SIZE))

        orig_ew = mask_idx.to(ew.dtype.element_ty)[:, None] * orig_ew
        mask_write = (toks_sfd_indices[:, None] >= 0) & (offs_feat[None, :] < TOP_K)

        tl.store(ew_sfd + toks_sfd_indices[:, None] * ew_sfd_stride_0 + offs_feat[None, :] * ew_sfd_stride_1, orig_ew, mask=mask_write)

def fused_pre_dispatch_assign_r(x_sfd, te_sfd, ew_sfd, x, te, ew, re_idx_mat):
    assert_is_matrix(x_sfd)
    assert_is_matrix(te_sfd)
    assert_is_matrix(ew_sfd)
    assert_is_matrix(x)
    assert_is_matrix(te)
    assert_is_matrix(ew)
    assert_is_matrix(re_idx_mat)

    num_ori_tokens = x.shape[0]
    num_features = x.shape[1]
    top_k = te.shape[1]
    num_cases = re_idx_mat.shape[1]
    num_cases_epd = max(16, 2 ** math.ceil(math.log2(num_cases)))

    grid = lambda META: (triton.cdiv(num_ori_tokens, 1) * (triton.cdiv(num_features, META['BLOCK_SIZE']) + 2 * triton.cdiv(top_k, META['BLOCK_SIZE'])), )

    fused_pre_dispatch_assign_r_kernel[grid](
        x_sfd, 
        te_sfd, 
        ew_sfd, 
        x, 
        te, 
        ew, 
        re_idx_mat,
        x_sfd.stride(0), 
        x_sfd.stride(1), 
        te_sfd.stride(0),
        te_sfd.stride(1),
        ew_sfd.stride(0),
        ew_sfd.stride(1),
        x.stride(0), 
        x.stride(1),
        te.stride(0),
        te.stride(1),
        ew.stride(0),
        ew.stride(1),
        re_idx_mat.stride(0),
        re_idx_mat.stride(1),
        TOP_K = top_k,
        NUM_FEATURES = num_features,
        NUM_CASES = num_cases,
        NUM_CASES_EPD = num_cases_epd,
    )


@triton.autotune(
    configs=[
        triton.Config({'BLOCK_SIZE': 1024}, num_stages=1, num_warps=8),
    ],
    key=['NUM_FEATURES'],
)
@triton.jit
def post_combine_assign_r_kernel(
    tokens_all, 
    tokens_merged, 
    re_idx_mat,
    tokens_all_stride_0,
    tokens_all_stride_1, 
    tokens_merged_stride_0,
    tokens_merged_stride_1, 
    re_idx_mat_stride_0,
    re_idx_mat_stride_1,
    NUM_FEATURES,
    NUM_CASES,
    NUM_CASES_EPD: tl.constexpr,
    BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(axis=0)
    num_pid_feat = tl.cdiv(NUM_FEATURES, BLOCK_SIZE)
    pid_orig_tok = pid  // num_pid_feat
    pid_feat_idx = pid  %  num_pid_feat

    offs_tok_epd = tl.arange(0, NUM_CASES_EPD)
    mask_tok_epd = (offs_tok_epd[:] < NUM_CASES)
    toks_sfd_indices = tl.load(re_idx_mat + pid_orig_tok * re_idx_mat_stride_0 + offs_tok_epd[:] * re_idx_mat_stride_1, mask=mask_tok_epd, other=-1)
    mask_idx = tl.where(toks_sfd_indices[:] >= 0, 1, 0)

    offs_feat = (pid_feat_idx * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE))

    orig_x = tl.load(tokens_merged + pid_orig_tok * tokens_merged_stride_0 + offs_feat[:] * tokens_merged_stride_1, mask=offs_feat[:] < NUM_FEATURES, other=0.0)
    orig_x = tl.broadcast_to(tl.reshape(orig_x, (1, BLOCK_SIZE)), (NUM_CASES_EPD, BLOCK_SIZE))

    new_x = mask_idx.to(tokens_merged.dtype.element_ty)[:, None] * orig_x
    mask_write = (toks_sfd_indices[:, None] >= 0) & (offs_feat[None, :] < NUM_FEATURES)

    tl.store(tokens_all + toks_sfd_indices[:, None] * tokens_all_stride_0 + offs_feat[None, :] * tokens_all_stride_1, new_x, mask=mask_write)


def post_combine_assign_r(tokens_all, tokens_merged, re_idx_mat):
    assert_is_matrix(tokens_all)
    assert_is_matrix(tokens_merged)
    assert_is_matrix(re_idx_mat)

    num_ori_tokens = tokens_merged.shape[0]
    num_features = tokens_merged.shape[1]
    num_cases = re_idx_mat.shape[1]
    num_cases_epd = max(16, 2 ** math.ceil(math.log2(num_cases)))

    grid = lambda META: (triton.cdiv(num_ori_tokens, 1) * triton.cdiv(num_features, META['BLOCK_SIZE']), )

    post_combine_assign_r_kernel[grid](
        tokens_all, 
        tokens_merged, 
        re_idx_mat,
        tokens_all.stride(0),
        tokens_all.stride(1), 
        tokens_merged.stride(0),
        tokens_merged.stride(1), 
        re_idx_mat.stride(0),
        re_idx_mat.stride(1),
        NUM_FEATURES = num_features,
        NUM_CASES = num_cases,
        NUM_CASES_EPD = num_cases_epd
    )



@triton.autotune(
    configs=[
        triton.Config({'BLOCK_SIZE': 128}, num_stages=1, num_warps=4),
    ],
    key=['NUM_TOKENS', 'NUM_DEVICES'],
)
@triton.jit
def pre_dispatch_0_kernel(
    re_idx_mat,
    num_tokens_per_device,
    top_expert, 
    global_experts, 
    re_idx_mat_stride_0,
    re_idx_mat_stride_1,
    num_tokens_per_device_stride_0,
    top_expert_stride_0,
    top_expert_stride_1,
    global_experts_stride_0,
    TOP_K,
    NUM_GLOBAL_EXPERTS,
    NUM_DEVICES,
    NUM_TOKENS,
    TOP_K_EPD: tl.constexpr,
    NUM_GLOBAL_EXPERTS_EPD: tl.constexpr,
    NUM_DEVICES_EPD: tl.constexpr,
    NUM_EXPERTS_PER_DEVICE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(axis=0)
    pid_tok = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    pid_topk = tl.arange(0, TOP_K_EPD)
    pid_exps = tl.arange(0, NUM_GLOBAL_EXPERTS_EPD)
    pid_devices = tl.arange(0, NUM_DEVICES_EPD)

    mask_te = (pid_tok[:, None] < NUM_TOKENS) & (pid_topk[None, :] < TOP_K)
    te_ids = tl.load(top_expert + pid_tok[:, None] * top_expert_stride_0 + pid_topk[None, :] * top_expert_stride_1, mask=mask_te, other=-1)
    exp_ids = tl.load(global_experts + pid_exps * global_experts_stride_0, mask=pid_exps < NUM_GLOBAL_EXPERTS, other=-2)
    device_ids = pid_exps // NUM_EXPERTS_PER_DEVICE

    mask_ids = te_ids[:, :, None] == exp_ids[None, None, :]
    device_ids = tl.where(mask_ids, device_ids[None, None, :], -1)
    device_ids = tl.max(device_ids, axis=1, keep_dims=False)
    mask_devices = pid_devices[None, :, None] == device_ids[:, None, :]
    mask_devices = tl.max(mask_devices.to(tl.int32), axis=2, keep_dims=False)

    cum_tokens_per_device_vals = tl.sum(mask_devices, axis=0, keep_dims=False)
    mask_devices = tl.where(mask_devices, 1, -1).to(tl.int32)

    tl.atomic_add(num_tokens_per_device + pid_devices[:] * num_tokens_per_device_stride_0, cum_tokens_per_device_vals, mask=pid_devices[:] < NUM_DEVICES)

    mask_write = (pid_tok[:, None] < NUM_TOKENS) & (pid_devices[None, :] < NUM_DEVICES)
    tl.store(re_idx_mat + pid_tok[:, None] * re_idx_mat_stride_0 + pid_devices[None, :] * re_idx_mat_stride_1, mask_devices, mask=mask_write)


@triton.autotune(
    configs=[
        triton.Config({'BLOCK_SIZE': 128}, num_stages=1, num_warps=4),
    ],
    key=['NUM_TOKENS'],
)
@triton.jit
def pre_dispatch_1_kernel(
    re_idx_mat,
    cum_idx_tokens,
    re_idx_mat_stride_0,
    re_idx_mat_stride_1,
    cum_idx_tokens_stride_0,
    NUM_TOKENS,
    BLOCK_SIZE: tl.constexpr
):
    pid_device = tl.program_id(axis=0)
    delta = 0
    if (pid_device > 0):
        delta = tl.load(cum_idx_tokens + (pid_device - 1) * cum_idx_tokens_stride_0).to(tl.int32)
    offs_tok = tl.arange(0, BLOCK_SIZE)
    tok_ptrs = re_idx_mat + pid_device * re_idx_mat_stride_0 + offs_tok[:] * re_idx_mat_stride_1

    for t in range(0, tl.cdiv(NUM_TOKENS, BLOCK_SIZE)):
        tmp_flags = tl.load(tok_ptrs, mask = offs_tok[:] < NUM_TOKENS - t * BLOCK_SIZE, other=-1)
        tmp_flags = tl.where(tmp_flags > 0, 1, 0)
        tmp_vals = tl.cumsum(tmp_flags).to(tl.int32) + delta - 1
        tl.store(tok_ptrs, tmp_vals, mask = tmp_flags > 0)

        tok_ptrs += BLOCK_SIZE * re_idx_mat_stride_1
        delta += tl.sum(tmp_flags)


def pre_dispatch(re_idx_mat, num_tokens_per_device, top_expert, global_experts, num_devices):
    assert_is_matrix(re_idx_mat)
    assert_is_matrix(top_expert)
    assert_is_vector(num_tokens_per_device)
    assert_is_vector(global_experts)

    num_experts_per_device = global_experts.numel() // num_devices
    num_tokens = top_expert.shape[0]
    top_k = top_expert.shape[1]
    top_k_epd = 2 ** math.ceil(math.log2(top_k))
    num_global_experts = global_experts.numel()
    num_global_experts_epd = 2 ** math.ceil(math.log2(num_global_experts))
    num_devices_epd = 2 ** math.ceil(math.log2(num_devices))

    grid_0 = lambda META: (triton.cdiv(num_tokens, META['BLOCK_SIZE']), )

    pre_dispatch_0_kernel[grid_0](
        re_idx_mat,
        num_tokens_per_device,
        top_expert, 
        global_experts, 
        re_idx_mat.stride(0),
        re_idx_mat.stride(1),
        num_tokens_per_device.stride(0),
        top_expert.stride(0),
        top_expert.stride(1),
        global_experts.stride(0),
        TOP_K = top_k,
        TOP_K_EPD = top_k_epd,
        NUM_GLOBAL_EXPERTS = num_global_experts,
        NUM_GLOBAL_EXPERTS_EPD = num_global_experts_epd,
        NUM_DEVICES = num_devices,
        NUM_DEVICES_EPD = num_devices_epd,
        NUM_TOKENS = num_tokens,
        NUM_EXPERTS_PER_DEVICE = num_experts_per_device
    )

    cum_idx_tokens = torch.cumsum(num_tokens_per_device, dim=0)

    grid_1 = lambda META: (triton.cdiv(num_devices, 1), )

    re_idx_mat = torch.transpose(re_idx_mat, 0, 1)

    pre_dispatch_1_kernel[grid_1](
        re_idx_mat,
        cum_idx_tokens,
        re_idx_mat.stride(0),
        re_idx_mat.stride(1),
        cum_idx_tokens.stride(0),
        NUM_TOKENS = num_tokens
    )

    re_idx_mat = torch.transpose(re_idx_mat, 0, 1)



@triton.autotune(
    configs=[
        triton.Config({'BLOCK_SIZE': 128}, num_stages=1, num_warps=4),
    ],
    key=['NUM_SFD_TOKENS'],
)
@triton.jit
def post_dispatch_0_kernel(
    re_idx_mat, 
    re_idx_mat_w, 
    num_tokens_per_expert,
    summed_te_sfd_r, 
    summed_ew_sfd_r, 
    local_experts,
    re_idx_mat_stride_0,
    re_idx_mat_stride_1, 
    re_idx_mat_w_stride_0,
    re_idx_mat_w_stride_1, 
    num_tokens_per_expert_stride_0,
    summed_te_sfd_r_stride_0,
    summed_te_sfd_r_stride_1, 
    summed_ew_sfd_r_stride_0, 
    summed_ew_sfd_r_stride_1, 
    local_experts_stride_0,
    TOP_K,
    NUM_SFD_TOKENS,
    NUM_LOCAL_EXPERTS,
    TOP_K_EPD: tl.constexpr,
    NUM_LOCAL_EXPERTS_EPD: tl.constexpr,
    BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(axis=0)
    pid_tok = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    pid_topk = tl.arange(0, TOP_K_EPD)
    pid_loc_exp = tl.arange(0, NUM_LOCAL_EXPERTS_EPD)

    loc_exps = tl.load(local_experts + pid_loc_exp[:] * local_experts_stride_0, mask = pid_loc_exp[:] < NUM_LOCAL_EXPERTS, other=-1)
    mask_toks = (pid_tok[:, None] < NUM_SFD_TOKENS) & (pid_topk[None, :] < TOP_K)
    summed_te_vals = tl.load(summed_te_sfd_r + pid_tok[:, None] * summed_te_sfd_r_stride_0 + pid_topk[None, :] * summed_te_sfd_r_stride_1, mask = mask_toks, other=-2)
    summed_ew_vals = tl.load(summed_ew_sfd_r + pid_tok[:, None] * summed_ew_sfd_r_stride_0 + pid_topk[None, :] * summed_ew_sfd_r_stride_1, mask = mask_toks, other=-2)

    mask_loc = loc_exps[None, :, None] == summed_te_vals[:, None, :]

    ew_vals = tl.where(mask_loc, summed_ew_vals[:, None, :], -1)
    ew_vals = tl.max(ew_vals, axis=2, keep_dims=False)

    mask_loc = tl.max(mask_loc, axis=2, keep_dims=False)
    loc_sums = tl.sum(mask_loc.to(tl.int32), axis=0, keep_dims=False)

    tl.atomic_add(num_tokens_per_expert + pid_loc_exp[:] * num_tokens_per_expert_stride_0, loc_sums, mask = pid_loc_exp[:] < NUM_LOCAL_EXPERTS)

    mask_loc = tl.where(mask_loc, 1, -1).to(tl.int32)
    mask_write = (pid_tok[:, None] < NUM_SFD_TOKENS) & (pid_loc_exp[None, :] < NUM_LOCAL_EXPERTS)

    tl.store(re_idx_mat + pid_tok[:, None] * re_idx_mat_stride_0 + pid_loc_exp[None, :] * re_idx_mat_stride_1, mask_loc, mask = mask_write)
    tl.store(re_idx_mat_w + pid_tok[:, None] * re_idx_mat_w_stride_0 + pid_loc_exp[None, :] * re_idx_mat_w_stride_1, ew_vals, mask = mask_write)


def post_dispatch(re_idx_mat, re_idx_mat_w, num_tokens_per_expert, summed_te_sfd_r, summed_ew_sfd_r, local_experts):
    assert_is_matrix(re_idx_mat)
    assert_is_matrix(re_idx_mat_w)
    assert_is_matrix(summed_te_sfd_r)
    assert_is_matrix(summed_ew_sfd_r)
    assert_is_vector(local_experts)
    assert_is_vector(num_tokens_per_expert)

    top_k = summed_te_sfd_r.shape[1]
    top_k_epd = 2 ** math.ceil(math.log2(top_k))
    num_sfd_tokens = summed_te_sfd_r.shape[0]
    num_local_experts = re_idx_mat.shape[1]
    num_local_experts_epd = 2 ** math.ceil(math.log2(num_local_experts))

    grid_0 = lambda META: (triton.cdiv(num_sfd_tokens, META['BLOCK_SIZE']), )

    post_dispatch_0_kernel[grid_0](
        re_idx_mat, 
        re_idx_mat_w, 
        num_tokens_per_expert,
        summed_te_sfd_r, 
        summed_ew_sfd_r, 
        local_experts,
        re_idx_mat.stride(0),
        re_idx_mat.stride(1), 
        re_idx_mat_w.stride(0),
        re_idx_mat_w.stride(1), 
        num_tokens_per_expert.stride(0),
        summed_te_sfd_r.stride(0),
        summed_te_sfd_r.stride(1), 
        summed_ew_sfd_r.stride(0), 
        summed_ew_sfd_r.stride(1), 
        local_experts.stride(0),
        TOP_K = top_k,
        NUM_SFD_TOKENS = num_sfd_tokens,
        NUM_LOCAL_EXPERTS = num_local_experts,
        TOP_K_EPD = top_k_epd,
        NUM_LOCAL_EXPERTS_EPD = num_local_experts_epd
    )

    cum_idx_tokens = torch.cumsum(num_tokens_per_expert, dim=0)

    grid_1 = lambda META: (triton.cdiv(num_local_experts, 1), )

    re_idx_mat = torch.transpose(re_idx_mat, 0, 1)

    pre_dispatch_1_kernel[grid_1](
        re_idx_mat,
        cum_idx_tokens,
        re_idx_mat.stride(0),
        re_idx_mat.stride(1),
        cum_idx_tokens.stride(0),
        NUM_TOKENS = num_sfd_tokens
    )

    re_idx_mat = torch.transpose(re_idx_mat, 0, 1)