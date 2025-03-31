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
        triton.Config({'BLOCK_SIZE': 8}, num_stages=1, num_warps=4),
    ],
    key=['num_tokens'],
)
@triton.jit
def identify_device_kernel(
    placement, 
    sorted_experts, 
    loc_exps,
    placement_stride_0,
    placement_stride_1, 
    sorted_experts_stride_0,
    sorted_experts_stride_1, 
    loc_exps_stride_0,
    num_tokens,
    num_experts,
    num_loc_exps,
    NUM_EXPERTS_EPD: tl.constexpr,
    BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(axis=0)

    offs_toks = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    offs_exps = tl.arange(0, NUM_EXPERTS_EPD)

    # Load global experts
    glo_exps = tl.load(loc_exps + offs_exps[:] * loc_exps_stride_0, mask = offs_exps[:] < num_experts, other = -1)

    # Load routed experts for each token
    srtd_exps = tl.load(sorted_experts + offs_toks[:, None] * sorted_experts_stride_0 + offs_exps[None, :] * sorted_experts_stride_1, \
        mask = (offs_toks[:, None] < num_tokens) & (offs_exps[None, :] < num_experts), other = -2)

    # Mask and get device indices
    mask_3d = srtd_exps[:, :, None] == glo_exps[None, None, :]
    device_ids = tl.where(mask_3d, offs_exps[None, None, :], -1)
    device_ids = tl.max(device_ids, axis=2, keep_dims=False)
    device_ids = device_ids // num_loc_exps

    # Save back
    tl.store(placement + offs_toks[:, None] * placement_stride_0 + offs_exps[None, :] * placement_stride_1, \
        device_ids, mask = (offs_toks[:, None] < num_tokens) & (offs_exps[None, :] < num_experts))

def identify_device(placement, sorted_experts, local_experts):
    assert_is_matrix(placement)
    assert_is_matrix(sorted_experts)
    assert_is_matrix(local_experts)

    num_tokens, num_experts = sorted_experts.shape
    _, num_loc_exps = local_experts.shape

    num_experts_epd = 2 ** math.ceil(math.log2(num_experts))

    grid = lambda META: (triton.cdiv(num_tokens, META['BLOCK_SIZE']), )

    loc_exps = local_experts.flatten()

    identify_device_kernel[grid](
        placement, 
        sorted_experts, 
        loc_exps, 
        placement.stride(0),
        placement.stride(1), 
        sorted_experts.stride(0),
        sorted_experts.stride(1), 
        loc_exps.stride(0),
        num_tokens,
        num_experts,
        num_loc_exps,
        NUM_EXPERTS_EPD = num_experts_epd
    )

@triton.jit
def get_qualified_devices_kernel(
    qualified_devices, 
    cum_topk_mask, 
    placement,
    qualified_devices_stride_0,
    qualified_devices_stride_1, 
    cum_topk_mask_stride_0,
    cum_topk_mask_stride_1, 
    placement_stride_0,
    placement_stride_1,
    top_k,
    max_devices_per_token
):
    pid = tl.program_id(axis=0)

    ctr = 0
    for i in range(0, tl.cdiv(top_k, 1)):
        flag = tl.load(cum_topk_mask + pid * cum_topk_mask_stride_0 + i * cum_topk_mask_stride_1)
        if (flag == 1):
            # Load this device from placement
            device = tl.load(placement + pid * placement_stride_0 + i * placement_stride_1)

            if (ctr < max_devices_per_token):
                # Save this device to qualified_devices
                tl.store(qualified_devices + pid * qualified_devices_stride_0 + ctr * qualified_devices_stride_1, device)

            ctr += 1

def get_qualified_devices(qualified_devices, cum_topk_mask, placement):
    assert_is_matrix(qualified_devices)
    assert_is_matrix(cum_topk_mask)
    assert_is_matrix(placement)

    num_tokens, max_devices_per_token = qualified_devices.shape
    top_k = cum_topk_mask.shape[1]

    grid = lambda META: (triton.cdiv(num_tokens, 1), )

    get_qualified_devices_kernel[grid](
        qualified_devices, 
        cum_topk_mask, 
        placement,
        qualified_devices.stride(0),
        qualified_devices.stride(1), 
        cum_topk_mask.stride(0),
        cum_topk_mask.stride(1), 
        placement.stride(0),
        placement.stride(1),
        top_k,
        max_devices_per_token
    )

@triton.jit
def rerouting_topk_kernel(
    selected_exps, 
    selected_ids,
    placement, 
    sorted_experts,
    qualified_devices,
    selected_exps_stride_0,
    selected_exps_stride_1, 
    selected_ids_stride_0,
    selected_ids_stride_1,
    placement_stride_0,
    placement_stride_1, 
    sorted_experts_stride_0,
    sorted_experts_stride_1,
    qualified_devices_stride_0,
    qualified_devices_stride_1,
    num_experts,
    top_k,
    num_qd,
    NUM_QD_EPD: tl.constexpr
):
    pid = tl.program_id(axis=0)

    offs_qd = tl.arange(0, NUM_QD_EPD)

    # Load qualified devices
    qd = tl.load(qualified_devices + pid * qualified_devices_stride_0 + offs_qd[:] * qualified_devices_stride_1, \
        mask = offs_qd[:] < num_qd, other = -1)

    ctr = 0
    for i in range(0, tl.cdiv(num_experts, 1)):
        this_device = tl.load(placement + pid * placement_stride_0 + i * placement_stride_1)

        if (tl.sum(qd == this_device) >= 1) and (ctr < top_k):
            this_exp = tl.load(sorted_experts + pid * sorted_experts_stride_0 + i * sorted_experts_stride_1)

            tl.store(selected_exps + pid * selected_exps_stride_0 + ctr * selected_exps_stride_1, this_exp)
            tl.store(selected_ids + pid * selected_ids_stride_0 + ctr * selected_ids_stride_1, i)

            ctr += 1

def rerouting_topk(selected_exps, selected_ids, placement, sorted_experts, qualified_devices):
    assert_is_matrix(selected_exps)
    assert_is_matrix(selected_ids)
    assert_is_matrix(placement)
    assert_is_matrix(sorted_experts)
    assert_is_matrix(qualified_devices)

    num_tokens, num_experts = placement.shape
    top_k = selected_exps.shape[1]
    num_qd = qualified_devices.shape[1]

    num_qd_epd = 2 ** math.ceil(math.log2(num_qd))

    grid = lambda META: (triton.cdiv(num_tokens, 1), )

    rerouting_topk_kernel[grid](
        selected_exps, 
        selected_ids,
        placement, 
        sorted_experts,
        qualified_devices,
        selected_exps.stride(0),
        selected_exps.stride(1), 
        selected_ids.stride(0),
        selected_ids.stride(1),
        placement.stride(0),
        placement.stride(1), 
        sorted_experts.stride(0),
        sorted_experts.stride(1),
        qualified_devices.stride(0),
        qualified_devices.stride(1),
        num_experts,
        top_k,
        num_qd,
        NUM_QD_EPD = num_qd_epd
    )

@triton.jit
def shuffle_indices_kernel(
    shuffled_ids, 
    selected_ids,
    shuffled_ids_stride_0,
    shuffled_ids_stride_1, 
    selected_ids_stride_0,
    selected_ids_stride_1,
    top_k,
    num_experts
):
    pid = tl.program_id(axis=0)

    for i in range(0, tl.cdiv(top_k, 1)):
        this_idx = tl.load(selected_ids + pid * selected_ids_stride_0 + i * selected_ids_stride_1)

        tl.store(shuffled_ids + pid * shuffled_ids_stride_0 + this_idx * shuffled_ids_stride_1, i)

    ctr = top_k - 1
    for i in range(tl.cdiv(top_k - 1, 1), -1, -1):
        if (tl.load(shuffled_ids + pid * shuffled_ids_stride_0 + i * shuffled_ids_stride_1) < 0):
            this_idx = tl.load(selected_ids + pid * selected_ids_stride_0 + ctr * selected_ids_stride_1)

            tl.store(shuffled_ids + pid * shuffled_ids_stride_0 + i * shuffled_ids_stride_1, this_idx)

            ctr -= 1

    for i in range(tl.cdiv(top_k, 1), tl.cdiv(num_experts, 1)):
        if (tl.load(shuffled_ids + pid * shuffled_ids_stride_0 + i * shuffled_ids_stride_1) < 0):
            tl.store(shuffled_ids + pid * shuffled_ids_stride_0 + i * shuffled_ids_stride_1, i)

def shuffle_indices(shuffled_ids, selected_ids):
    assert_is_matrix(shuffled_ids)
    assert_is_matrix(selected_ids)

    num_tokens, top_k = selected_ids.shape
    num_experts = shuffled_ids.shape[1]

    grid = lambda META: (triton.cdiv(num_tokens, 1), )

    shuffle_indices_kernel[grid](
        shuffled_ids, 
        selected_ids,
        shuffled_ids.stride(0),
        shuffled_ids.stride(1), 
        selected_ids.stride(0),
        selected_ids.stride(1),
        top_k,
        num_experts
    )

@triton.autotune(
    configs=[
        triton.Config({'BLOCK_SIZE': 8}, num_stages=1, num_warps=4),
    ],
    key=['num_tokens'],
)
@triton.jit
def rerouting_dist_kernel(
    dist, 
    sorted_weights, 
    sorted_experts, 
    shuffled_ids,
    dist_stride_0, 
    dist_stride_1, 
    sorted_weights_stride_0, 
    sorted_weights_stride_1, 
    sorted_experts_stride_0, 
    sorted_experts_stride_1, 
    shuffled_ids_stride_0,
    shuffled_ids_stride_1,
    num_tokens,
    num_experts,
    NUM_EXPERTS_EPD: tl.constexpr,
    BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(axis=0)

    offs_toks = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    offs_exps = tl.arange(0, NUM_EXPERTS_EPD)

    # Load the shuffled weights
    ids = tl.load(shuffled_ids + offs_toks[:, None] * shuffled_ids_stride_0 + offs_exps[None, :] * shuffled_ids_stride_1, \
        mask = (offs_toks[:, None] < num_tokens) & (offs_exps[None, :] < num_experts), other = -1)

    ws = tl.load(sorted_weights + offs_toks[:, None] * sorted_weights_stride_0 + ids[:, :] * sorted_weights_stride_1, \
        mask = (ids[:, :] >= 0), other = 0.0)

    sorted_exps = tl.load(sorted_experts + offs_toks[:, None] * sorted_experts_stride_0 + offs_exps[None, :] * sorted_experts_stride_1, \
        mask = (offs_toks[:, None] < num_tokens) & (offs_exps[None, :] < num_experts), other = -2)

    # Save back
    tl.store(dist + offs_toks[:, None] * dist_stride_0 + sorted_exps[:, :] * dist_stride_1, \
        ws, mask = (sorted_exps[:, :] >= 0))

def rerouting_dist(dist, sorted_weights, sorted_experts, shuffled_ids):
    assert_is_matrix(dist)
    assert_is_matrix(sorted_weights)
    assert_is_matrix(sorted_experts)
    assert_is_matrix(shuffled_ids)

    num_tokens, num_experts = dist.shape

    num_experts_epd = 2 ** math.ceil(math.log2(num_experts))

    grid = lambda META: (triton.cdiv(num_tokens, META['BLOCK_SIZE']), )

    rerouting_dist_kernel[grid](
        dist, 
        sorted_weights, 
        sorted_experts, 
        shuffled_ids,
        dist.stride(0), 
        dist.stride(1), 
        sorted_weights.stride(0), 
        sorted_weights.stride(1), 
        sorted_experts.stride(0), 
        sorted_experts.stride(1), 
        shuffled_ids.stride(0),
        shuffled_ids.stride(1),
        num_tokens,
        num_experts,
        NUM_EXPERTS_EPD = num_experts_epd
    )

@triton.jit
def sim_based_routing_kernel(
    selected_exps, 
    sorted_experts,
    placement, 
    qualified_devices, 
    tab_experts, 
    tab_placement,
    selected_exps_stride_0, 
    selected_exps_stride_1,
    sorted_experts_stride_0,
    sorted_experts_stride_1,
    placement_stride_0, 
    placement_stride_1, 
    qualified_devices_stride_0,
    qualified_devices_stride_1, 
    tab_experts_stride_0, 
    tab_experts_stride_1, 
    tab_placement_stride_0,
    tab_placement_stride_1,
    top_k,
    num_qd,
    search_space,
    NUM_QD_EPD: tl.constexpr,
    TOP_K_EPD: tl.constexpr
):
    pid = tl.program_id(axis=0)

    offs_qd = tl.arange(0, NUM_QD_EPD)
    offs_topk = tl.arange(0, TOP_K_EPD)

    # Load the qualified devices
    qd = tl.load(qualified_devices + pid * qualified_devices_stride_0 + offs_qd[:] * qualified_devices_stride_1, \
        mask = offs_qd[:] < num_qd, other = -1)

    # Sequential expert replacement
    for i in range(0, tl.cdiv(top_k, 1)):
        this_dev = tl.load(placement + pid * placement_stride_0 + i * placement_stride_1)
        this_exp = tl.load(sorted_experts + pid * sorted_experts_stride_0 + i * sorted_experts_stride_1)
        used_exps = tl.load(selected_exps + pid * selected_exps_stride_0 + offs_topk[:] * selected_exps_stride_1, \
                mask = offs_topk[:] < top_k, other = -1)
        if (tl.sum(qd == this_dev) >= 1) and (tl.sum(used_exps == this_exp) == 0):
            # Write back
            tl.store(selected_exps + pid * selected_exps_stride_0 + i * selected_exps_stride_1, this_exp)
        else:
            # In other cases we need to replace by traverse the table
            ctr = 0
            for j in range(0, tl.cdiv(search_space, 1)):
                dev_candidate = tl.load(tab_placement + this_exp * tab_placement_stride_0 + j * tab_placement_stride_1)
                if (tl.sum(qd == dev_candidate) >= 1):
                    exp_candidate = tl.load(tab_experts + this_exp * tab_experts_stride_0 + j * tab_experts_stride_1)
                    if (tl.sum(used_exps == exp_candidate) == 0):
                        if (ctr == 0):
                            # Write the replaced expert back
                            tl.store(selected_exps + pid * selected_exps_stride_0 + i * selected_exps_stride_1, exp_candidate)
                            ctr += 1

def sim_based_routing(selected_exps, sorted_experts, placement, qualified_devices, tab_experts, tab_placement):
    assert_is_matrix(selected_exps)
    assert_is_matrix(sorted_experts)
    assert_is_matrix(placement)
    assert_is_matrix(qualified_devices)
    assert_is_matrix(tab_experts)
    assert_is_matrix(tab_placement)

    num_tokens, top_k = selected_exps.shape
    num_qd = qualified_devices.shape[1]
    search_space = tab_experts.shape[1]

    num_qd_epd = 2 ** math.ceil(math.log2(num_qd))
    top_k_epd = 2 ** math.ceil(math.log2(top_k))

    grid = lambda META: (triton.cdiv(num_tokens, 1), )

    sim_based_routing_kernel[grid](
        selected_exps, 
        sorted_experts,
        placement, 
        qualified_devices, 
        tab_experts, 
        tab_placement,
        selected_exps.stride(0), 
        selected_exps.stride(1), 
        sorted_experts.stride(0),
        sorted_experts.stride(1),
        placement.stride(0), 
        placement.stride(1), 
        qualified_devices.stride(0),
        qualified_devices.stride(1), 
        tab_experts.stride(0), 
        tab_experts.stride(1), 
        tab_placement.stride(0),
        tab_placement.stride(1),
        top_k,
        num_qd,
        search_space,
        NUM_QD_EPD = num_qd_epd,
        TOP_K_EPD = top_k_epd
    )

@triton.autotune(
    configs=[
        triton.Config({'BLOCK_SIZE': 8}, num_stages=1, num_warps=4),
    ],
    key=['num_tokens'],
)
@triton.jit
def identify_ids_from_sorted_exps_kernel(
    selected_ids_topk, 
    selected_exps, 
    sorted_experts,
    selected_ids_topk_stride_0, 
    selected_ids_topk_stride_1,
    selected_exps_stride_0, 
    selected_exps_stride_1, 
    sorted_experts_stride_0,
    sorted_experts_stride_1,
    num_tokens,
    top_k,
    num_experts,
    TOP_K_EPD: tl.constexpr,
    NUM_EXPERTS_EPD: tl.constexpr,
    BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(axis=0)

    offs_toks = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    offs_topk = tl.arange(0, TOP_K_EPD)
    offs_exps = tl.arange(0, NUM_EXPERTS_EPD)

    # Load selected_exps
    sltd_exps = tl.load(selected_exps + offs_toks[:, None] * selected_exps_stride_0 + offs_topk[None, :] * selected_exps_stride_1, \
        mask = (offs_toks[:, None] < num_tokens) & (offs_topk[None, :] < top_k), other = -1)

    # Load sorted_experts
    srtd_exps = tl.load(sorted_experts + offs_toks[:, None] * sorted_experts_stride_0 + offs_exps[None, :] * sorted_experts_stride_1, \
        mask = (offs_toks[:, None] < num_tokens) & (offs_exps[None, :] < num_experts), other = -2)

    # Get the indices of selected_exps from sorted_experts
    mask_3d = sltd_exps[:, :, None] == srtd_exps[:, None, :]
    sltd_ids = tl.where(mask_3d, offs_exps[None, None, :], -1)
    sltd_ids = tl.max(sltd_ids, axis=2, keep_dims=False)

    # Save back
    tl.store(selected_ids_topk + offs_toks[:, None] * selected_ids_topk_stride_0 + offs_topk[None, :] * selected_ids_topk_stride_1, \
        sltd_ids, mask = (offs_toks[:, None] < num_tokens) & (offs_topk[None, :] < top_k))


def identify_ids_from_sorted_exps(selected_ids_topk, selected_exps, sorted_experts):
    assert_is_matrix(selected_ids_topk)
    assert_is_matrix(selected_exps)
    assert_is_matrix(sorted_experts)

    num_tokens, top_k = selected_exps.shape
    num_experts = sorted_experts.shape[1]

    top_k_epd = 2 ** math.ceil(math.log2(top_k))
    num_experts_epd = 2 ** math.ceil(math.log2(num_experts))

    grid = lambda META: (triton.cdiv(num_tokens, META['BLOCK_SIZE']), )

    identify_ids_from_sorted_exps_kernel[grid](
        selected_ids_topk, 
        selected_exps, 
        sorted_experts,
        selected_ids_topk.stride(0), 
        selected_ids_topk.stride(1),
        selected_exps.stride(0), 
        selected_exps.stride(1), 
        sorted_experts.stride(0),
        sorted_experts.stride(1),
        num_tokens,
        top_k,
        num_experts,
        TOP_K_EPD = top_k_epd,
        NUM_EXPERTS_EPD = num_experts_epd
    )

@triton.jit
def shuffle_indices_sim_based_kernel(
    shuffled_ids, 
    selected_ids,
    shuffled_ids_stride_0, 
    shuffled_ids_stride_1, 
    selected_ids_stride_0,
    selected_ids_stride_1,
    top_k,
    num_experts
):
    pid = tl.program_id(axis=0)

    # 1st loop
    for i in range(0, tl.cdiv(top_k, 1)):
        this_idx = tl.load(selected_ids + pid * selected_ids_stride_0 + i * selected_ids_stride_1)
        tl.store(shuffled_ids + pid * shuffled_ids_stride_0 + this_idx * shuffled_ids_stride_1, i)
    
    # 2nd loop
    ctr_write = 0
    for i in range(0, tl.cdiv(top_k, 1)):
        this_write = tl.load(shuffled_ids + pid * shuffled_ids_stride_0 + i * shuffled_ids_stride_1)
        if (this_write < 0):
            ctr_write += 1
            ctr_load = 0
            # Search from selected_ids to get the proper candidate
            for j in range(0, tl.cdiv(top_k, 1)):
                this_load = tl.load(selected_ids + pid * selected_ids_stride_0 + j * selected_ids_stride_1)
                if (this_load >= top_k):
                    ctr_load += 1
                    if (ctr_load == ctr_write):
                        tl.store(shuffled_ids + pid * shuffled_ids_stride_0 + i * shuffled_ids_stride_1, this_load)

    # Saving back (3rd loop)
    for i in range(tl.cdiv(top_k, 1), tl.cdiv(num_experts, 1)):
        this_idx = tl.load(shuffled_ids + pid * shuffled_ids_stride_0 + i * shuffled_ids_stride_1)
        if (this_idx < 0):
            tl.store(shuffled_ids + pid * shuffled_ids_stride_0 + i * shuffled_ids_stride_1, i)

def shuffle_indices_sim_based(shuffled_ids, selected_ids):
    assert_is_matrix(shuffled_ids)
    assert_is_matrix(selected_ids)

    num_tokens, top_k = selected_ids.shape
    num_experts = shuffled_ids.shape[1]

    top_k_epd = 2 ** math.ceil(math.log2(top_k))
    num_experts_epd = 2 ** math.ceil(math.log2(num_experts))

    grid = lambda META: (triton.cdiv(num_tokens, 1), )

    shuffle_indices_sim_based_kernel[grid](
        shuffled_ids, 
        selected_ids,
        shuffled_ids.stride(0), 
        shuffled_ids.stride(1), 
        selected_ids.stride(0),
        selected_ids.stride(1),
        top_k,
        num_experts
    )