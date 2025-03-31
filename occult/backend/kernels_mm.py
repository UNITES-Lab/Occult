import torch
import triton
import triton.language as tl
from dataclasses import dataclass

@dataclass
class TritonConfig:
    BLOCK_T: int = 128
    BLOCK_N: int = 128
    BLOCK_K: int = 32
    # BLOCK_SIZE: int = 64
    NUM_STAGES: int = 3
    NUM_WARPS: int = 4
    GROUP_T: int = 128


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
        triton.Config({
            'BLOCK_SIZE_T': TritonConfig.BLOCK_T,
            'BLOCK_SIZE_K': TritonConfig.BLOCK_K,
            'BLOCK_SIZE_N': TritonConfig.BLOCK_N,
            'GROUP_SIZE_T': TritonConfig.GROUP_T,
        }, num_stages=TritonConfig.NUM_STAGES, num_warps=TritonConfig.NUM_WARPS)
    ],
    key=['WORKLOAD_PER_EXPERT', 'NUM_FEATURES_IN', 'NUM_FEATURES_OUT'],
)
@triton.jit
def sfd_to_epd_mm_r_kernel(
    output_epd,
    input_sfd, 
    weights, 
    re_idx_mat,
    output_epd_stride_0,
    output_epd_stride_1,
    input_sfd_stride_0,
    input_sfd_stride_1,
    weights_stride_0,
    weights_stride_1,
    weights_stride_2,
    re_idx_mat_stride_0,
    re_idx_mat_stride_1,
    NUM_EXPERTS,
    NUM_FEATURES_IN,
    NUM_FEATURES_OUT,
    WORKLOAD_PER_EXPERT,
    BLOCK_SIZE_T: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    GROUP_SIZE_T: tl.constexpr,
):
    # pid = tl.program_id(axis=0)
    # num_out_blocks = tl.cdiv(NUM_FEATURES_OUT, BLOCK_SIZE_N)
    # num_tok_blocks = tl.cdiv(WORKLOAD_PER_EXPERT, BLOCK_SIZE_T)

    # pid_this_exp = (pid  // (num_tok_blocks * num_out_blocks))
    # pid_load_tok = (pid  %  (num_tok_blocks * num_out_blocks))  // num_out_blocks
    # pid_out_feat = (pid  %  (num_tok_blocks * num_out_blocks))  %  num_out_blocks

    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    num_pid_m = tl.num_programs(0)
    num_pid_n = tl.num_programs(1)
    pid_n, pid_m = tl.swizzle2d(pid_n, pid_m, num_pid_n, num_pid_m, GROUP_SIZE_T)

    pid_this_exp = pid_m % NUM_EXPERTS
    pid_load_tok = pid_m // NUM_EXPERTS
    pid_out_feat = pid_n

    offs_tok = (pid_load_tok * BLOCK_SIZE_T + tl.arange(0, BLOCK_SIZE_T))
    tok_idx_ptrs = re_idx_mat + pid_this_exp * re_idx_mat_stride_0 + offs_tok[:] * re_idx_mat_stride_1
    tok_idx_epd = tl.load(tok_idx_ptrs, mask=offs_tok[:] < WORKLOAD_PER_EXPERT, other=-1)

    offs_k = tl.arange(0, BLOCK_SIZE_K)
    offs_out = (pid_out_feat * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N))
    
    toks_sfd_ptrs = input_sfd + offs_tok[:, None] * input_sfd_stride_0 + offs_k[None, :] * input_sfd_stride_1
    w_ptrs = weights + pid_this_exp * weights_stride_0 + offs_k[:, None] * weights_stride_1 + offs_out[None, :] * weights_stride_2

    accumulator = tl.zeros((BLOCK_SIZE_T, BLOCK_SIZE_N), dtype=tl.float32)

    for k in range(0, tl.cdiv(NUM_FEATURES_IN, BLOCK_SIZE_K)):
        mask_tok_sfd = (tok_idx_epd[:, None] >= 0) & (offs_k[None, :] < NUM_FEATURES_IN - k * BLOCK_SIZE_K)
        mask_w = (offs_k[:, None] < NUM_FEATURES_IN - k * BLOCK_SIZE_K) & (offs_out[None, :] < NUM_FEATURES_OUT)
    
        a = tl.load(toks_sfd_ptrs, mask=mask_tok_sfd, other=0.0).to(tl.bfloat16)
        b = tl.load(w_ptrs, mask=mask_w, other=0.0).to(tl.bfloat16)

        # We accumulate along the K dimension.
        accumulator = tl.dot(a, b, accumulator)
        
        # Advance the ptrs to the next K block.
        toks_sfd_ptrs += BLOCK_SIZE_K * input_sfd_stride_1
        w_ptrs += BLOCK_SIZE_K * weights_stride_1
    
    c = accumulator.to(output_epd.dtype.element_ty)

    toks_epd_ptrs = output_epd + tok_idx_epd[:, None] * output_epd_stride_0 + offs_out[None, :] * output_epd_stride_1
    mask_write = (tok_idx_epd[:, None] >= 0) & (offs_out[None, :] < NUM_FEATURES_OUT)

    tl.store(toks_epd_ptrs, c, mask=mask_write)

def sfd_to_epd_mm_r(output_epd, input_sfd, weights, re_idx_mat):
    assert_is_matrix(output_epd)
    assert_is_matrix(input_sfd)
    assert_is_matrix(re_idx_mat)

    assert len(weights.shape) == 3

    num_local_experts = re_idx_mat.shape[1]
    num_features_in = weights.shape[1]
    num_features_out = weights.shape[2]
    workload_per_expert = re_idx_mat.shape[0]

    # # Transpose re_idx_mat for kernel
    # grid = lambda META: (triton.cdiv(num_local_experts, 1) * \
    #                      triton.cdiv(workload_per_expert, META['BLOCK_SIZE_T']) * \
    #                      triton.cdiv(num_features_out, META['BLOCK_SIZE_N']), )

    grid = lambda META: (triton.cdiv(num_local_experts, 1) * \
                         triton.cdiv(workload_per_expert, META['BLOCK_SIZE_T']), \
                         triton.cdiv(num_features_out, META['BLOCK_SIZE_N']), )

    re_idx_mat = torch.transpose(re_idx_mat, 0, 1)

    sfd_to_epd_mm_r_kernel[grid](
        output_epd,
        input_sfd, 
        weights, 
        re_idx_mat,
        output_epd.stride(0),
        output_epd.stride(1),
        input_sfd.stride(0),
        input_sfd.stride(1),
        weights.stride(0),
        weights.stride(1),
        weights.stride(2),
        re_idx_mat.stride(0),
        re_idx_mat.stride(1),
        NUM_EXPERTS = num_local_experts,
        NUM_FEATURES_IN = num_features_in,
        NUM_FEATURES_OUT = num_features_out,
        WORKLOAD_PER_EXPERT = workload_per_expert,
    )


@triton.autotune(
    configs=[
        triton.Config({
            'BLOCK_SIZE_T': TritonConfig.BLOCK_T,
            'BLOCK_SIZE_K': TritonConfig.BLOCK_K,
            'BLOCK_SIZE_N': TritonConfig.BLOCK_N,
            'GROUP_SIZE_T': TritonConfig.GROUP_T,
        }, num_stages=TritonConfig.NUM_STAGES, num_warps=TritonConfig.NUM_WARPS)
    ],
    key=['WORKLOAD_PER_EXPERT', 'NUM_FEATURES_IN', 'NUM_FEATURES_OUT'],
)
@triton.jit
def fused_sfd_to_epd_backward_r_w_kernel(
    input_epd_grad, 
    weights_grad, 
    input_epd, 
    weights, 
    output_sfd_grad, 
    re_idx_mat, 
    re_idx_mat_w,
    input_epd_grad_stride_0,
    input_epd_grad_stride_1, 
    weights_grad_stride_0, 
    weights_grad_stride_1, 
    weights_grad_stride_2, 
    input_epd_stride_0, 
    input_epd_stride_1, 
    weights_stride_0, 
    weights_stride_1, 
    weights_stride_2, 
    output_sfd_grad_stride_0, 
    output_sfd_grad_stride_1, 
    re_idx_mat_stride_0, 
    re_idx_mat_stride_1, 
    re_idx_mat_w_stride_0,
    re_idx_mat_w_stride_1,
    NUM_EXPERTS,
    NUM_FEATURES_IN,
    NUM_FEATURES_OUT,
    WORKLOAD_PER_EXPERT,
    GROUP_SIZE_T: tl.constexpr,
    BLOCK_SIZE_T: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr
):
    # pid = tl.program_id(axis=0)
    exp_split = tl.cdiv(NUM_EXPERTS, 1)
    K_split = tl.cdiv(NUM_FEATURES_IN, BLOCK_SIZE_K)
    first_T_split = tl.cdiv(WORKLOAD_PER_EXPERT, BLOCK_SIZE_T)
    second_N_split = tl.cdiv(NUM_FEATURES_OUT, BLOCK_SIZE_N)

    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    num_pid_m = tl.num_programs(0)
    num_pid_n = tl.num_programs(1)
    pid_n, pid_m = tl.swizzle2d(pid_n, pid_m, num_pid_n, num_pid_m, GROUP_SIZE_T)

    # first_part = exp_split * K_split * first_T_split

    # if (pid < first_part):
    if (pid_n < first_T_split):
        # pid_this_exp_0 = (pid  // (first_T_split * K_split))
        # pid_load_tok   = (pid  %  (first_T_split * K_split))  // K_split
        # pid_in_feat_0  = (pid  %  (first_T_split * K_split))  %  K_split

        pid_this_exp_0 = pid_m % NUM_EXPERTS
        pid_in_feat_0  = pid_m // NUM_EXPERTS
        pid_load_tok   = pid_n

        offs_tok_0 = (pid_load_tok * BLOCK_SIZE_T + tl.arange(0, BLOCK_SIZE_T))
        tok_idx_ptrs_0 = re_idx_mat + pid_this_exp_0 * re_idx_mat_stride_0 + offs_tok_0[:] * re_idx_mat_stride_1
        tok_idx_epd_0 = tl.load(tok_idx_ptrs_0, mask=offs_tok_0[:] < WORKLOAD_PER_EXPERT, other=-1)

        ## Define the diagonal matrix for expert weights
        row_idx = tl.arange(0, BLOCK_SIZE_T)
        col_idx = tl.arange(0, BLOCK_SIZE_T)
        diag_vals = tl.load(re_idx_mat_w + pid_this_exp_0 * re_idx_mat_w_stride_0 + offs_tok_0[:] * re_idx_mat_w_stride_1, mask=offs_tok_0[:] < WORKLOAD_PER_EXPERT, other=-1)
        diag_mat = tl.where(row_idx[:, None] == col_idx[None, :], diag_vals[:, None], 0.0)

        offs_out_0 = tl.arange(0, BLOCK_SIZE_N)
        offs_in_0 = (pid_in_feat_0 * BLOCK_SIZE_K + tl.arange(0, BLOCK_SIZE_K))
        
        toks_sfd_ptrs_0 = output_sfd_grad + offs_tok_0[:, None] * output_sfd_grad_stride_0 + offs_out_0[None, :] * output_sfd_grad_stride_1
        w_ptrs_0 = weights + pid_this_exp_0 * weights_stride_0 + offs_in_0[:, None] * weights_stride_1 + offs_out_0[None, :] * weights_stride_2

        accumulator_0 = tl.zeros((BLOCK_SIZE_T, BLOCK_SIZE_K), dtype=tl.float32)

        for o in range(0, tl.cdiv(NUM_FEATURES_OUT, BLOCK_SIZE_N)):
            mask_tok_epd_0 = (tok_idx_epd_0[:, None] >= 0) & (offs_out_0[None, :] < NUM_FEATURES_OUT - o * BLOCK_SIZE_N)
            mask_w_0 = (offs_in_0[:, None] < NUM_FEATURES_IN) & (offs_out_0[None, :] < NUM_FEATURES_OUT - o * BLOCK_SIZE_N)
        
            a_0 = tl.load(toks_sfd_ptrs_0, mask=mask_tok_epd_0, other=0.0).to(tl.bfloat16)
            b_0 = tl.load(w_ptrs_0, mask=mask_w_0, other=0.0).to(tl.bfloat16)

            # We accumulate along the K dimension.
            accumulator_0 = tl.dot(a_0, b_0.trans(1, 0), accumulator_0)
            
            # Advance the ptrs to the next K block.
            toks_sfd_ptrs_0 += BLOCK_SIZE_N * output_sfd_grad_stride_1
            w_ptrs_0 += BLOCK_SIZE_N * weights_stride_2

        c_0 = tl.dot(diag_mat.to(tl.float32), accumulator_0).to(input_epd_grad.dtype.element_ty)

        toks_epd_ptrs_0 = input_epd_grad + tok_idx_epd_0[:, None] * input_epd_grad_stride_0 + offs_in_0[None, :] * input_epd_grad_stride_1
        mask_write_0 = (tok_idx_epd_0[:, None] >= 0) & (offs_in_0[None, :] < NUM_FEATURES_IN)

        tl.store(toks_epd_ptrs_0, c_0, mask=mask_write_0)
    else:
        # pid = pid - first_part

        # pid_this_exp_1 = (pid  // (K_split * second_N_split))
        # pid_in_feat_1  = (pid  %  (K_split * second_N_split))  // second_N_split
        # pid_out_feat_1 = (pid  %  (K_split * second_N_split))  %  second_N_split

        pid_this_exp_1 = pid_m % NUM_EXPERTS
        pid_in_feat_1  = pid_m // NUM_EXPERTS
        pid_out_feat_1 = pid_n - first_T_split

        offs_in_1 = (pid_in_feat_1 * BLOCK_SIZE_K + tl.arange(0, BLOCK_SIZE_K))
        offs_out_1 = (pid_out_feat_1 * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N))

        offs_tok_1 = tl.arange(0, BLOCK_SIZE_T)

        ## Define the diagonal matrix for expert weights
        row_idx = tl.arange(0, BLOCK_SIZE_T)
        col_idx = tl.arange(0, BLOCK_SIZE_T)

        accumulator_1 = tl.zeros((BLOCK_SIZE_K, BLOCK_SIZE_N), dtype=tl.float32)

        for t in range(0, tl.cdiv(WORKLOAD_PER_EXPERT, BLOCK_SIZE_T)):
            tok_idx_ptrs_1 = re_idx_mat + pid_this_exp_1 * re_idx_mat_stride_0 + offs_tok_1[:] * re_idx_mat_stride_1
            tok_idx_epd_1 = tl.load(tok_idx_ptrs_1, mask=offs_tok_1[:] < WORKLOAD_PER_EXPERT, other=-1)

            diag_vals = tl.load(re_idx_mat_w + pid_this_exp_1 * re_idx_mat_w_stride_0 + offs_tok_1[:] * re_idx_mat_w_stride_1, mask=offs_tok_1[:] < WORKLOAD_PER_EXPERT, other=-1)
            diag_mat = tl.where(row_idx[:, None] == col_idx[None, :], diag_vals[:, None], 0.0).to(output_sfd_grad.dtype.element_ty)

            toks_in_sfd_ptrs_1 = input_epd + offs_tok_1[:, None] * input_epd_stride_0 + offs_in_1[None, :] * input_epd_stride_1            
            toks_out_sfd_grad_ptrs_1 = output_sfd_grad + offs_tok_1[:, None] * output_sfd_grad_stride_0 + offs_out_1[None, :] * output_sfd_grad_stride_1

            mask_in_1 = (tok_idx_epd_1[:, None] >= 0) & (offs_in_1[None, :] < NUM_FEATURES_IN)
            mask_out_1 = (tok_idx_epd_1[:, None] >= 0) & (offs_out_1[None, :] < NUM_FEATURES_OUT)

            a_1 = tl.load(toks_in_sfd_ptrs_1, mask=mask_in_1, other=0.0).to(tl.bfloat16)
            b_1 = tl.load(toks_out_sfd_grad_ptrs_1, mask=mask_out_1, other=0.0).to(tl.bfloat16)

            # We accumulate along the K dimension.
            accumulator_1 = tl.dot(a_1.trans(1, 0), tl.dot(diag_mat, b_1).to(input_epd_grad.dtype.element_ty), accumulator_1)

            offs_tok_1 += BLOCK_SIZE_T

        c_1 = accumulator_1.to(weights_grad.dtype.element_ty)

        w_grad_ptrs = weights_grad + pid_this_exp_1 * weights_grad_stride_0 + offs_in_1[:, None] * weights_grad_stride_1 + offs_out_1[None, :] * weights_grad_stride_2
        mask_w_write = (offs_in_1[:, None] < NUM_FEATURES_IN) & (offs_out_1[None, :] < NUM_FEATURES_OUT)

        tl.store(w_grad_ptrs, c_1, mask=mask_w_write)


def fused_sfd_to_epd_backward_r_w(
    input_epd_grad, weights_grad, 
    input_epd, weights, output_sfd_grad, re_idx_mat, re_idx_mat_w
):
    assert_is_matrix(input_epd_grad)
    assert_is_matrix(input_epd)
    assert_is_matrix(output_sfd_grad)
    assert_is_matrix(re_idx_mat)
    assert_is_matrix(re_idx_mat_w)

    assert len(weights.shape) == 3 and len(weights_grad.shape) == 3

    num_local_experts = re_idx_mat.shape[1]
    num_features_in = weights.shape[1]
    num_features_out = weights.shape[2]
    workload_per_expert = re_idx_mat.shape[0]

    # # Transpose re_idx_mat for kernel
    # grid = lambda META: (triton.cdiv(num_local_experts, 1) * \
    #                      triton.cdiv(workload_per_expert, META['BLOCK_SIZE_T']) * \
    #                      triton.cdiv(num_features_in, META['BLOCK_SIZE_K']) + \
    #                      triton.cdiv(num_local_experts, 1) * \
    #                      triton.cdiv(num_features_in, META['BLOCK_SIZE_K']) * \
    #                      triton.cdiv(num_features_out, META['BLOCK_SIZE_N']), )

    grid = lambda META: (triton.cdiv(num_local_experts, 1) * \
                         triton.cdiv(num_features_in, META['BLOCK_SIZE_K']), \
                        (triton.cdiv(workload_per_expert, META['BLOCK_SIZE_T']) + \
                         triton.cdiv(num_features_out, META['BLOCK_SIZE_N'])))

    re_idx_mat = torch.transpose(re_idx_mat, 0, 1)
    re_idx_mat_w = torch.transpose(re_idx_mat_w, 0, 1)

    fused_sfd_to_epd_backward_r_w_kernel[grid](
        input_epd_grad, 
        weights_grad, 
        input_epd, 
        weights, 
        output_sfd_grad, 
        re_idx_mat, 
        re_idx_mat_w,
        input_epd_grad.stride(0),
        input_epd_grad.stride(1), 
        weights_grad.stride(0), 
        weights_grad.stride(1), 
        weights_grad.stride(2), 
        input_epd.stride(0), 
        input_epd.stride(1), 
        weights.stride(0), 
        weights.stride(1), 
        weights.stride(2), 
        output_sfd_grad.stride(0), 
        output_sfd_grad.stride(1), 
        re_idx_mat.stride(0), 
        re_idx_mat.stride(1), 
        re_idx_mat_w.stride(0),
        re_idx_mat_w.stride(1),
        NUM_EXPERTS = num_local_experts,
        NUM_FEATURES_IN = num_features_in,
        NUM_FEATURES_OUT = num_features_out,
        WORKLOAD_PER_EXPERT = workload_per_expert,
    )

@triton.autotune(
    configs=[
        triton.Config({
            'BLOCK_SIZE_T': TritonConfig.BLOCK_T,
            'BLOCK_SIZE_K': TritonConfig.BLOCK_K,
            'BLOCK_SIZE_N': TritonConfig.BLOCK_N,
            'GROUP_SIZE_T': TritonConfig.GROUP_T,
        }, num_stages=TritonConfig.NUM_STAGES, num_warps=TritonConfig.NUM_WARPS)
    ],
    key=['WORKLOAD_PER_EXPERT', 'NUM_FEATURES_IN', 'NUM_FEATURES_OUT'],
)
@triton.jit
def epd_to_sfd_mm_r_kernel(
    output_sfd,  
    input_epd, 
    weights,  
    re_idx_mat,
    re_idx_mat_w,
    output_sfd_stride_0,
    output_sfd_stride_1,  
    input_epd_stride_0,
    input_epd_stride_1, 
    weights_stride_0,
    weights_stride_1,
    weights_stride_2,  
    re_idx_mat_stride_0,
    re_idx_mat_stride_1,
    re_idx_mat_w_stride_0,
    re_idx_mat_w_stride_1,
    NUM_EXPERTS,
    NUM_FEATURES_IN,
    NUM_FEATURES_OUT,
    WORKLOAD_PER_EXPERT,
    GROUP_SIZE_T: tl.constexpr,
    BLOCK_SIZE_T: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
):
    # pid = tl.program_id(axis=0)
    # num_out_blocks = tl.cdiv(NUM_FEATURES_OUT, BLOCK_SIZE_N)
    # num_tok_blocks = tl.cdiv(WORKLOAD_PER_EXPERT, BLOCK_SIZE_T)

    # pid_this_exp = (pid  // (num_tok_blocks * num_out_blocks))
    # pid_load_tok = (pid  %  (num_tok_blocks * num_out_blocks))  // num_out_blocks
    # pid_out_feat = (pid  %  (num_tok_blocks * num_out_blocks))  %  num_out_blocks

    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    num_pid_m = tl.num_programs(0)
    num_pid_n = tl.num_programs(1)
    pid_n, pid_m = tl.swizzle2d(pid_n, pid_m, num_pid_n, num_pid_m, GROUP_SIZE_T)

    pid_this_exp = pid_m % NUM_EXPERTS
    pid_load_tok = pid_m // NUM_EXPERTS
    pid_out_feat = pid_n

    offs_tok = (pid_load_tok * BLOCK_SIZE_T + tl.arange(0, BLOCK_SIZE_T))
    tok_idx_ptrs = re_idx_mat + pid_this_exp * re_idx_mat_stride_0 + offs_tok[:] * re_idx_mat_stride_1
    tok_idx_epd = tl.load(tok_idx_ptrs, mask=offs_tok[:] < WORKLOAD_PER_EXPERT, other=-1)

    offs_k = tl.arange(0, BLOCK_SIZE_K)
    offs_out = (pid_out_feat * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N))
    
    toks_epd_ptrs = input_epd + tok_idx_epd[:, None] * input_epd_stride_0 + offs_k[None, :] * input_epd_stride_1
    w_ptrs = weights + pid_this_exp * weights_stride_0 + offs_k[:, None] * weights_stride_1 + offs_out[None, :] * weights_stride_2

    # toks_sfd_ptrs = output_sfd + offs_tok[:, None] * output_sfd_stride_0 + offs_out[None, :] * output_sfd_stride_1
    # mask_write = (tok_idx_epd[:, None] >= 0) & (offs_out[None, :] < NUM_FEATURES_OUT)

    # c_0 = tl.load(toks_sfd_ptrs, mask=mask_write, other=0.0)

    accumulator = tl.zeros((BLOCK_SIZE_T, BLOCK_SIZE_N), dtype=tl.float32)
    # accumulator = c_0.to(tl.float32)

    for k in range(0, tl.cdiv(NUM_FEATURES_IN, BLOCK_SIZE_K)):
        mask_tok_epd = (tok_idx_epd[:, None] >= 0) & (offs_k[None, :] < NUM_FEATURES_IN - k * BLOCK_SIZE_K)
        mask_w = (offs_k[:, None] < NUM_FEATURES_IN - k * BLOCK_SIZE_K) & (offs_out[None, :] < NUM_FEATURES_OUT)
    
        a = tl.load(toks_epd_ptrs, mask=mask_tok_epd, other=0.0).to(tl.bfloat16)
        b = tl.load(w_ptrs, mask=mask_w, other=0.0).to(tl.bfloat16)

        # We accumulate along the K dimension.
        accumulator = tl.dot(a, b, accumulator)
        
        # Advance the ptrs to the next K block.
        toks_epd_ptrs += BLOCK_SIZE_K * input_epd_stride_1
        w_ptrs += BLOCK_SIZE_K * weights_stride_1
    
    ew_vals = tl.load(re_idx_mat_w + pid_this_exp * re_idx_mat_w_stride_0 + offs_tok[:] * re_idx_mat_w_stride_1, mask=offs_tok[:] < WORKLOAD_PER_EXPERT, other=-1)
    ew_vals = tl.where(ew_vals == -1, 0.0, ew_vals).to(tl.float32)

    c = ew_vals[:, None] * accumulator

    toks_sfd_ptrs = output_sfd + offs_tok[:, None] * output_sfd_stride_0 + offs_out[None, :] * output_sfd_stride_1
    mask_write = (tok_idx_epd[:, None] >= 0) & (offs_out[None, :] < NUM_FEATURES_OUT)

    tl.atomic_add(toks_sfd_ptrs, c, mask=mask_write)

    # tl.store(toks_sfd_ptrs, c.to(input_epd.dtype.element_ty), mask=mask_write)

def epd_to_sfd_mm_r(output_sfd, input_epd, weights, re_idx_mat, re_idx_mat_w):
    assert_is_matrix(output_sfd)
    assert_is_matrix(input_epd)
    assert_is_matrix(re_idx_mat)
    assert_is_matrix(re_idx_mat_w)

    assert len(weights.shape) == 3

    num_local_experts = re_idx_mat.shape[1]
    num_features_in = weights.shape[1]
    num_features_out = weights.shape[2]
    workload_per_expert = re_idx_mat.shape[0]

    # # Transpose re_idx_mat for kernel
    # grid = lambda META: (triton.cdiv(num_local_experts, 1) * \
    #                      triton.cdiv(workload_per_expert, META['BLOCK_SIZE_T']) * \
    #                      triton.cdiv(num_features_out, META['BLOCK_SIZE_N']), )

    grid = lambda META: (triton.cdiv(num_local_experts, 1) * \
                         triton.cdiv(workload_per_expert, META['BLOCK_SIZE_T']), \
                         triton.cdiv(num_features_out, META['BLOCK_SIZE_N']))

    re_idx_mat = torch.transpose(re_idx_mat, 0, 1)
    re_idx_mat_w = torch.transpose(re_idx_mat_w, 0, 1)

    epd_to_sfd_mm_r_kernel[grid](
        output_sfd,  
        input_epd, 
        weights,  
        re_idx_mat,
        re_idx_mat_w,
        output_sfd.stride(0),
        output_sfd.stride(1),  
        input_epd.stride(0),
        input_epd.stride(1), 
        weights.stride(0),
        weights.stride(1),
        weights.stride(2),  
        re_idx_mat.stride(0),
        re_idx_mat.stride(1),
        re_idx_mat_w.stride(0),
        re_idx_mat_w.stride(1),
        NUM_EXPERTS = num_local_experts,
        NUM_FEATURES_IN = num_features_in,
        NUM_FEATURES_OUT = num_features_out,
        WORKLOAD_PER_EXPERT = workload_per_expert,
    )


@triton.autotune(
    configs=[
        triton.Config({
            'BLOCK_SIZE_T': TritonConfig.BLOCK_T,
            'BLOCK_SIZE_K': TritonConfig.BLOCK_K,
            'BLOCK_SIZE_N': TritonConfig.BLOCK_N,
            'GROUP_SIZE_T': TritonConfig.GROUP_T,
        }, num_stages=TritonConfig.NUM_STAGES, num_warps=TritonConfig.NUM_WARPS)
    ],
    key=['WORKLOAD_PER_EXPERT', 'NUM_FEATURES_IN', 'NUM_FEATURES_OUT'],
)
@triton.jit
def fused_epd_to_sfd_backward_r_kernel(
    input_sfd_grad, 
    weights_grad, 
    input_sfd, 
    weights, 
    output_epd_grad, 
    re_idx_mat,
    input_sfd_grad_stride_0,
    input_sfd_grad_stride_1, 
    weights_grad_stride_0,
    weights_grad_stride_1,
    weights_grad_stride_2, 
    input_sfd_stride_0,
    input_sfd_stride_1, 
    weights_stride_0,
    weights_stride_1,
    weights_stride_2, 
    output_epd_grad_stride_0,
    output_epd_grad_stride_1, 
    re_idx_mat_stride_0,
    re_idx_mat_stride_1,
    NUM_EXPERTS,
    NUM_FEATURES_IN,
    NUM_FEATURES_OUT,
    WORKLOAD_PER_EXPERT,
    GROUP_SIZE_T: tl.constexpr,
    BLOCK_SIZE_T: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
):
    # pid = tl.program_id(axis=0)
    exp_split = tl.cdiv(NUM_EXPERTS, 1)
    K_split = tl.cdiv(NUM_FEATURES_IN, BLOCK_SIZE_K)
    first_T_split = tl.cdiv(WORKLOAD_PER_EXPERT, BLOCK_SIZE_T)
    second_N_split = tl.cdiv(NUM_FEATURES_OUT, BLOCK_SIZE_N)

    # first_part = exp_split * K_split * first_T_split

    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    num_pid_m = tl.num_programs(0)
    num_pid_n = tl.num_programs(1)
    pid_n, pid_m = tl.swizzle2d(pid_n, pid_m, num_pid_n, num_pid_m, GROUP_SIZE_T)

    # if (pid < first_part):
    if (pid_n < first_T_split):
        # pid_this_exp_0 = (pid  // (first_T_split * K_split))
        # pid_load_tok   = (pid  %  (first_T_split * K_split))  // K_split
        # pid_in_feat_0  = (pid  %  (first_T_split * K_split))  %  K_split

        pid_this_exp_0 = pid_m % NUM_EXPERTS
        pid_in_feat_0  = pid_m // NUM_EXPERTS
        pid_load_tok   = pid_n

        offs_tok_0 = (pid_load_tok * BLOCK_SIZE_T + tl.arange(0, BLOCK_SIZE_T))
        tok_idx_ptrs_0 = re_idx_mat + pid_this_exp_0 * re_idx_mat_stride_0 + offs_tok_0[:] * re_idx_mat_stride_1
        tok_idx_epd_0 = tl.load(tok_idx_ptrs_0, mask=offs_tok_0[:] < WORKLOAD_PER_EXPERT, other=-1)

        offs_out_0 = tl.arange(0, BLOCK_SIZE_N)
        offs_in_0 = (pid_in_feat_0 * BLOCK_SIZE_K + tl.arange(0, BLOCK_SIZE_K))
        
        toks_epd_ptrs_0 = output_epd_grad + tok_idx_epd_0[:, None] * output_epd_grad_stride_0 + offs_out_0[None, :] * output_epd_grad_stride_1
        w_ptrs_0 = weights + pid_this_exp_0 * weights_stride_0 + offs_in_0[:, None] * weights_stride_1 + offs_out_0[None, :] * weights_stride_2

        # toks_sfd_ptrs_0 = input_sfd_grad + offs_tok_0[:, None] * input_sfd_grad_stride_0 + offs_in_0[None, :] * input_sfd_grad_stride_1
        # mask_write_0 = (tok_idx_epd_0[:, None] >= 0) & (offs_in_0[None, :] < NUM_FEATURES_IN)

        # c_0 = tl.load(toks_sfd_ptrs_0, mask=mask_write_0, other=0.0)

        accumulator_0 = tl.zeros((BLOCK_SIZE_T, BLOCK_SIZE_K), dtype=tl.float32)
        # accumulator_0 = c_0.to(tl.float32)

        for o in range(0, tl.cdiv(NUM_FEATURES_OUT, BLOCK_SIZE_N)):
            mask_tok_epd_0 = (tok_idx_epd_0[:, None] >= 0) & (offs_out_0[None, :] < NUM_FEATURES_OUT - o * BLOCK_SIZE_N)
            mask_w_0 = (offs_in_0[:, None] < NUM_FEATURES_IN) & (offs_out_0[None, :] < NUM_FEATURES_OUT - o * BLOCK_SIZE_N)
        
            a_0 = tl.load(toks_epd_ptrs_0, mask=mask_tok_epd_0, other=0.0).to(tl.bfloat16)
            b_0 = tl.load(w_ptrs_0, mask=mask_w_0, other=0.0).to(tl.bfloat16)

            # We accumulate along the K dimension.
            accumulator_0 = tl.dot(a_0, b_0.trans(1, 0), accumulator_0)
            
            # Advance the ptrs to the next K block.
            toks_epd_ptrs_0 += BLOCK_SIZE_N * output_epd_grad_stride_1
            w_ptrs_0 += BLOCK_SIZE_N * weights_stride_2

        toks_sfd_ptrs_0 = input_sfd_grad + offs_tok_0[:, None] * input_sfd_grad_stride_0 + offs_in_0[None, :] * input_sfd_grad_stride_1
        mask_write_0 = (tok_idx_epd_0[:, None] >= 0) & (offs_in_0[None, :] < NUM_FEATURES_IN)

        tl.atomic_add(toks_sfd_ptrs_0, accumulator_0, mask=mask_write_0)

        # tl.store(toks_sfd_ptrs_0, accumulator_0.to(input_sfd_grad.dtype.element_ty), mask=mask_write_0)
    else:
        # pid = pid - first_part

        # pid_this_exp_1 = (pid  // (K_split * second_N_split))
        # pid_in_feat_1  = (pid  %  (K_split * second_N_split))  // second_N_split
        # pid_out_feat_1 = (pid  %  (K_split * second_N_split))  %  second_N_split

        pid_this_exp_1 = pid_m % NUM_EXPERTS
        pid_in_feat_1  = pid_m // NUM_EXPERTS
        pid_out_feat_1 = pid_n - first_T_split

        offs_in_1 = (pid_in_feat_1 * BLOCK_SIZE_K + tl.arange(0, BLOCK_SIZE_K))
        offs_out_1 = (pid_out_feat_1 * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N))

        offs_tok_1 = tl.arange(0, BLOCK_SIZE_T)

        accumulator_1 = tl.zeros((BLOCK_SIZE_K, BLOCK_SIZE_N), dtype=tl.float32)

        for t in range(0, tl.cdiv(WORKLOAD_PER_EXPERT, BLOCK_SIZE_T)):
            tok_idx_ptrs_1 = re_idx_mat + pid_this_exp_1 * re_idx_mat_stride_0 + offs_tok_1[:] * re_idx_mat_stride_1
            tok_idx_epd_1 = tl.load(tok_idx_ptrs_1, mask=offs_tok_1[:] < WORKLOAD_PER_EXPERT, other=-1)

            toks_in_sfd_ptrs_1 = input_sfd + offs_tok_1[:, None] * input_sfd_stride_0 + offs_in_1[None, :] * input_sfd_stride_1            
            toks_out_epd_grad_ptrs_1 = output_epd_grad + tok_idx_epd_1[:, None] * output_epd_grad_stride_0 + offs_out_1[None, :] * output_epd_grad_stride_1

            mask_in_1 = (tok_idx_epd_1[:, None] >= 0) & (offs_in_1[None, :] < NUM_FEATURES_IN)
            mask_out_1 = (tok_idx_epd_1[:, None] >= 0) & (offs_out_1[None, :] < NUM_FEATURES_OUT)

            a_1 = tl.load(toks_in_sfd_ptrs_1, mask=mask_in_1, other=0.0).to(tl.bfloat16)
            b_1 = tl.load(toks_out_epd_grad_ptrs_1, mask=mask_out_1, other=0.0).to(tl.bfloat16)

            # We accumulate along the K dimension.
            accumulator_1 = tl.dot(a_1.trans(1, 0), b_1, accumulator_1)

            offs_tok_1 += BLOCK_SIZE_T

        c_1 = accumulator_1.to(weights_grad.dtype.element_ty)

        w_grad_ptrs = weights_grad + pid_this_exp_1 * weights_grad_stride_0 + offs_in_1[:, None] * weights_grad_stride_1 + offs_out_1[None, :] * weights_grad_stride_2
        mask_w_write = (offs_in_1[:, None] < NUM_FEATURES_IN) & (offs_out_1[None, :] < NUM_FEATURES_OUT)

        tl.store(w_grad_ptrs, c_1, mask=mask_w_write)

def fused_epd_to_sfd_backward_r(
    input_sfd_grad, weights_grad, 
    input_sfd, weights, output_epd_grad, re_idx_mat
):
    assert_is_matrix(input_sfd_grad)
    assert_is_matrix(input_sfd)
    assert_is_matrix(output_epd_grad)
    assert_is_matrix(re_idx_mat)

    assert len(weights.shape) == 3 and len(weights_grad.shape) == 3

    num_local_experts = re_idx_mat.shape[1]
    num_features_in = weights.shape[1]
    num_features_out = weights.shape[2]
    workload_per_expert = re_idx_mat.shape[0]

    # # Transpose re_idx_mat for kernel
    # grid = lambda META: (triton.cdiv(num_local_experts, 1) * \
    #                      triton.cdiv(workload_per_expert, META['BLOCK_SIZE_T']) * \
    #                      triton.cdiv(num_features_in, META['BLOCK_SIZE_K']) + \
    #                      triton.cdiv(num_local_experts, 1) * \
    #                      triton.cdiv(num_features_in, META['BLOCK_SIZE_K']) * \
    #                      triton.cdiv(num_features_out, META['BLOCK_SIZE_N']), )

    grid = lambda META: (triton.cdiv(num_local_experts, 1) * \
                         triton.cdiv(num_features_in, META['BLOCK_SIZE_K']), \
                        (triton.cdiv(workload_per_expert, META['BLOCK_SIZE_T']) + \
                         triton.cdiv(num_features_out, META['BLOCK_SIZE_N'])))

    re_idx_mat = torch.transpose(re_idx_mat, 0, 1)

    fused_epd_to_sfd_backward_r_kernel[grid](
        input_sfd_grad, 
        weights_grad, 
        input_sfd, 
        weights, 
        output_epd_grad, 
        re_idx_mat,
        input_sfd_grad.stride(0),
        input_sfd_grad.stride(1), 
        weights_grad.stride(0),
        weights_grad.stride(1),
        weights_grad.stride(2), 
        input_sfd.stride(0),
        input_sfd.stride(1), 
        weights.stride(0),
        weights.stride(1),
        weights.stride(2), 
        output_epd_grad.stride(0),
        output_epd_grad.stride(1), 
        re_idx_mat.stride(0),
        re_idx_mat.stride(1),
        NUM_EXPERTS = num_local_experts,
        NUM_FEATURES_IN = num_features_in,
        NUM_FEATURES_OUT = num_features_out,
        WORKLOAD_PER_EXPERT = workload_per_expert,
    )
