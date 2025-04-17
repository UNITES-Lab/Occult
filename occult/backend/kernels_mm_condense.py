import torch
import triton
import triton.language as tl
from dataclasses import dataclass

@dataclass
class TritonConfig:
    BLOCK_T: int = 128
    BLOCK_N: int = 128
    BLOCK_K: int = 32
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
            'BLOCK_SIZE_K': TritonConfig.BLOCK_K,
            'BLOCK_SIZE_N': TritonConfig.BLOCK_N,
            'GROUP_SIZE_T': TritonConfig.GROUP_T,
        }, num_stages=TritonConfig.NUM_STAGES, num_warps=TritonConfig.NUM_WARPS)
    ],
    key=['NUM_FEATURES_IN', 'NUM_FEATURES_OUT'],
)
@triton.jit
def sfd_to_epd_condense_kernel(
    output_epd,
    input_sfd, 
    weights, 
    exps_list, 
    tiles_list_sfd, 
    tiles_list_epd,
    output_epd_stride_0,
    output_epd_stride_1,
    input_sfd_stride_0,
    input_sfd_stride_1,
    weights_stride_0,
    weights_stride_1,
    weights_stride_2,
    exps_list_stride_0,
    tiles_list_sfd_stride_0,
    tiles_list_sfd_stride_1,
    tiles_list_epd_stride_0,
    tiles_list_epd_stride_1,
    NUM_FEATURES_IN,
    NUM_FEATURES_OUT,
    BLOCK_SIZE_T: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    GROUP_SIZE_T: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    num_pid_m = tl.num_programs(0)
    num_pid_n = tl.num_programs(1)
    pid_out_feat, pid_m = tl.swizzle2d(pid_n, pid_m, num_pid_n, num_pid_m, GROUP_SIZE_T)

    pid_this_exp = tl.load(exps_list + pid_m * exps_list_stride_0)

    t_ids = tl.arange(0, BLOCK_SIZE_T)
    toks_epd_ids = tl.load(tiles_list_epd + pid_m * tiles_list_epd_stride_0 + t_ids[:] * tiles_list_epd_stride_1)
    toks_sfd_ids = tl.load(tiles_list_sfd + pid_m * tiles_list_sfd_stride_0 + t_ids[:] * tiles_list_sfd_stride_1)

    offs_k = tl.arange(0, BLOCK_SIZE_K)
    offs_out = (pid_out_feat * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N))
    
    mask_toks_epd_ids = toks_epd_ids[:, None] >= 0
    mask_offs_out = offs_out[None, :] < NUM_FEATURES_OUT

    toks_sfd_ptrs = input_sfd + toks_sfd_ids[:, None] * input_sfd_stride_0 + offs_k[None, :] * input_sfd_stride_1
    w_ptrs = weights + pid_this_exp * weights_stride_0 + \
            offs_k[:, None] * weights_stride_1 + offs_out[None, :] * weights_stride_2

    accumulator = tl.zeros((BLOCK_SIZE_T, BLOCK_SIZE_N), dtype=tl.float32)

    for k in range(0, tl.cdiv(NUM_FEATURES_IN, BLOCK_SIZE_K)):
        mask_tok_sfd = mask_toks_epd_ids & (offs_k[None, :] < NUM_FEATURES_IN - k * BLOCK_SIZE_K)
        mask_w = (offs_k[:, None] < NUM_FEATURES_IN - k * BLOCK_SIZE_K) & mask_offs_out

        a = tl.load(toks_sfd_ptrs, mask=mask_tok_sfd, other=0.0)
        b = tl.load(w_ptrs, mask=mask_w, other=0.0)

        accumulator = tl.dot(a, b, accumulator)

        toks_sfd_ptrs += BLOCK_SIZE_K * input_sfd_stride_1
        w_ptrs += BLOCK_SIZE_K * weights_stride_1
    
    c = accumulator.to(output_epd.dtype.element_ty)

    toks_epd_ptrs = output_epd + toks_epd_ids[:, None] * output_epd_stride_0 + offs_out[None, :] * output_epd_stride_1
    mask_write = (toks_epd_ids[:, None] >= 0) & (offs_out[None, :] < NUM_FEATURES_OUT)

    tl.store(toks_epd_ptrs, c, mask=mask_write)

def sfd_to_epd_condense(output_epd, input_sfd, weights, exps_list, tiles_list_sfd, tiles_list_epd):
    assert_is_matrix(output_epd)
    assert_is_matrix(input_sfd)
    assert_is_tensor(weights, 3)
    assert_is_vector(exps_list)
    assert_is_matrix(tiles_list_sfd)
    assert_is_matrix(tiles_list_epd)

    assert tiles_list_sfd.shape[-1] == tiles_list_epd.shape[-1] and \
        exps_list.numel() == tiles_list_sfd.shape[0] == tiles_list_epd.shape[0]

    num_features_in = weights.shape[1]
    num_features_out = weights.shape[2]

    grid = lambda META: (triton.cdiv(exps_list.numel(), 1), \
                         triton.cdiv(num_features_out, META['BLOCK_SIZE_N']), )

    sfd_to_epd_condense_kernel[grid](
        output_epd,
        input_sfd, 
        weights, 
        exps_list, 
        tiles_list_sfd, 
        tiles_list_epd,
        output_epd.stride(0),
        output_epd.stride(1),
        input_sfd.stride(0),
        input_sfd.stride(1),
        weights.stride(0),
        weights.stride(1),
        weights.stride(2),
        exps_list.stride(0),
        tiles_list_sfd.stride(0),
        tiles_list_sfd.stride(1),
        tiles_list_epd.stride(0),
        tiles_list_epd.stride(1),
        NUM_FEATURES_IN = num_features_in,
        NUM_FEATURES_OUT = num_features_out,
        BLOCK_SIZE_T = tiles_list_sfd.shape[-1],
    )


@triton.autotune(
    configs=[
        triton.Config({
            'BLOCK_SIZE_K': TritonConfig.BLOCK_K,
            'BLOCK_SIZE_N': TritonConfig.BLOCK_N,
            'GROUP_SIZE_T': TritonConfig.GROUP_T,
        }, num_stages=TritonConfig.NUM_STAGES, num_warps=TritonConfig.NUM_WARPS)
    ],
    key=['NUM_FEATURES_IN', 'NUM_FEATURES_OUT'],
)
@triton.jit
def fused_sfd_to_epd_backward_condense_toks_kernel(
    input_epd_grad,
    weights,
    output_sfd_grad,
    exps_list,
    tiles_list_sfd,
    tiles_list_epd,
    tiles_list_w,
    input_epd_grad_stride_0,
    input_epd_grad_stride_1,
    weights_stride_0,
    weights_stride_1,
    weights_stride_2,
    output_sfd_grad_stride_0,
    output_sfd_grad_stride_1,
    exps_list_stride_0,
    tiles_list_sfd_stride_0,
    tiles_list_sfd_stride_1,
    tiles_list_epd_stride_0,
    tiles_list_epd_stride_1,
    tiles_list_w_stride_0,
    tiles_list_w_stride_1,
    NUM_FEATURES_IN,
    NUM_FEATURES_OUT,
    GROUP_SIZE_T: tl.constexpr,
    BLOCK_SIZE_T: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    num_pid_m = tl.num_programs(0)
    num_pid_n = tl.num_programs(1)
    pid_in_feat, pid_m = tl.swizzle2d(pid_n, pid_m, num_pid_n, num_pid_m, GROUP_SIZE_T)

    pid_this_exp = tl.load(exps_list + pid_m * exps_list_stride_0)

    t_ids = tl.arange(0, BLOCK_SIZE_T)
    toks_epd_ids = tl.load(tiles_list_epd + pid_m * tiles_list_epd_stride_0 + t_ids[:] * tiles_list_epd_stride_1)
    toks_sfd_ids = tl.load(tiles_list_sfd + pid_m * tiles_list_sfd_stride_0 + t_ids[:] * tiles_list_sfd_stride_1)

    ## Define the diagonal matrix for expert weights
    diag_vals = tl.load(tiles_list_w + pid_m * tiles_list_w_stride_0 + t_ids[:] * tiles_list_w_stride_1)
    diag_mat = tl.where(t_ids[:, None] == t_ids[None, :], diag_vals[:, None], 0.0)

    offs_out = tl.arange(0, BLOCK_SIZE_K)
    offs_in = (pid_in_feat * BLOCK_SIZE_T + tl.arange(0, BLOCK_SIZE_T))
    
    mask_offs_toks_epd_ids = toks_epd_ids[:, None] >= 0
    mask_offs_in = offs_in[:, None] < NUM_FEATURES_IN

    toks_sfd_ptrs = output_sfd_grad + toks_sfd_ids[:, None] * output_sfd_grad_stride_0 + offs_out[None, :] * output_sfd_grad_stride_1
    w_ptrs = weights + pid_this_exp * weights_stride_0 + offs_in[:, None] * weights_stride_1 + offs_out[None, :] * weights_stride_2

    accumulator = tl.zeros((BLOCK_SIZE_T, BLOCK_SIZE_T), dtype=tl.float32)

    for o in range(0, NUM_FEATURES_OUT, BLOCK_SIZE_K):
        mask_tok_epd = mask_offs_toks_epd_ids & (offs_out[None, :] < NUM_FEATURES_OUT - o)
        mask_w = mask_offs_in & (offs_out[None, :] < NUM_FEATURES_OUT - o)
    
        a = tl.load(toks_sfd_ptrs, mask=mask_tok_epd, other=0.0)
        b = tl.load(w_ptrs, mask=mask_w, other=0.0)

        accumulator = tl.dot(a, b.trans(1, 0), accumulator)

        toks_sfd_ptrs += BLOCK_SIZE_K * output_sfd_grad_stride_1
        w_ptrs += BLOCK_SIZE_K * weights_stride_2

    c = tl.dot(diag_mat.to(tl.float32), accumulator).to(input_epd_grad.dtype.element_ty)

    toks_epd_ptrs = input_epd_grad + toks_epd_ids[:, None] * input_epd_grad_stride_0 + offs_in[None, :] * input_epd_grad_stride_1
    mask_write = (toks_epd_ids[:, None] >= 0) & (offs_in[None, :] < NUM_FEATURES_IN)

    tl.store(toks_epd_ptrs, c, mask=mask_write)

@triton.autotune(
    configs=[
        triton.Config({
            'BLOCK_SIZE_K': TritonConfig.BLOCK_K,
            'BLOCK_SIZE_N': TritonConfig.BLOCK_N,
            'GROUP_SIZE_T': TritonConfig.GROUP_T,
        }, num_stages=TritonConfig.NUM_STAGES, num_warps=TritonConfig.NUM_WARPS)
    ],
    key=['NUM_EXPERTS', 'NUM_TILES', 'NUM_FEATURES_IN', 'NUM_FEATURES_OUT'],
)
@triton.jit
def fused_sfd_to_epd_backward_condense_w_kernel(
    weights_grad, 
    input_epd, 
    output_sfd_grad,
    exp_bounds,
    exps_list,
    tiles_list_sfd,
    tiles_list_epd,
    tiles_list_w,
    weights_grad_stride_0,
    weights_grad_stride_1,
    weights_grad_stride_2,
    input_epd_stride_0,
    input_epd_stride_1,
    output_sfd_grad_stride_0,
    output_sfd_grad_stride_1,
    exp_bounds_stride_0,
    exps_list_stride_0,
    tiles_list_sfd_stride_0,
    tiles_list_sfd_stride_1,
    tiles_list_epd_stride_0,
    tiles_list_epd_stride_1,
    tiles_list_w_stride_0,
    tiles_list_w_stride_1,
    NUM_EXPERTS,
    NUM_TILES,
    NUM_FEATURES_IN,
    NUM_FEATURES_OUT,
    GROUP_SIZE_T: tl.constexpr,
    BLOCK_SIZE_T: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    num_pid_m = tl.num_programs(0)
    num_pid_n = tl.num_programs(1)
    pid_out_feat, pid_in_feat = tl.swizzle2d(pid_n, pid_m, num_pid_n, num_pid_m, GROUP_SIZE_T)

    offs_in = (pid_in_feat * BLOCK_SIZE_T + tl.arange(0, BLOCK_SIZE_T))
    offs_out = (pid_out_feat * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N))

    mask_offs_in = offs_in[None, :] < NUM_FEATURES_IN
    mask_offs_out = offs_out[None, :] < NUM_FEATURES_OUT

    input_epd = input_epd + offs_in[None, :] * input_epd_stride_1
    output_sfd_grad = output_sfd_grad + offs_out[None, :] * output_sfd_grad_stride_1

    t_ids = tl.arange(0, BLOCK_SIZE_K)

    accumulator = tl.zeros((BLOCK_SIZE_T, BLOCK_SIZE_N), dtype=tl.float32)

    for exp in range(0, NUM_EXPERTS):
        accumulator = tl.where(True, 0.0, accumulator)

        this_exp_start_tile = tl.load(exp_bounds + exp * exp_bounds_stride_0)
        this_exp_end_tile = tl.load(exp_bounds + (exp + 1) * exp_bounds_stride_0)

        for tile in range(this_exp_start_tile, this_exp_end_tile):
            for t in range(0, BLOCK_SIZE_T, BLOCK_SIZE_K):
                toks_epd_ids = tl.load(tiles_list_epd + tile * tiles_list_epd_stride_0 + (t + t_ids[:]) * tiles_list_epd_stride_1)
                toks_sfd_ids = tl.load(tiles_list_sfd + tile * tiles_list_sfd_stride_0 + (t + t_ids[:]) * tiles_list_sfd_stride_1)

                diag_vals = tl.load(tiles_list_w + tile * tiles_list_w_stride_0 + (t + t_ids[:]) * tiles_list_w_stride_1)
                diag_mat = tl.where(t_ids[:, None] == t_ids[None, :], diag_vals[:, None], 0.0).to(output_sfd_grad.dtype.element_ty)

                toks_in_sfd_ptrs = input_epd + toks_epd_ids[:, None] * input_epd_stride_0            
                toks_out_sfd_grad_ptrs = output_sfd_grad + toks_sfd_ids[:, None] * output_sfd_grad_stride_0

                mask_in = (toks_epd_ids[:, None] >= 0) & mask_offs_in
                mask_out = (toks_epd_ids[:, None] >= 0) & mask_offs_out

                a = tl.load(toks_in_sfd_ptrs, mask=mask_in, other=0.0)
                b = tl.load(toks_out_sfd_grad_ptrs, mask=mask_out, other=0.0)

                accumulator = tl.dot(a.trans(1, 0), tl.dot(diag_mat, b).to(output_sfd_grad.dtype.element_ty), accumulator)
        
        c = accumulator.to(weights_grad.dtype.element_ty)

        w_grad_ptrs = weights_grad + exp * weights_grad_stride_0 + offs_in[:, None] * weights_grad_stride_1 + offs_out[None, :] * weights_grad_stride_2
        mask_w_write = (offs_in[:, None] < NUM_FEATURES_IN) & (offs_out[None, :] < NUM_FEATURES_OUT)

        tl.store(w_grad_ptrs, c, mask=mask_w_write)


def fused_sfd_to_epd_backward_condense(
    input_epd_grad, weights_grad, input_epd, weights, output_sfd_grad, \
    exp_bounds, exps_list, tiles_list_sfd, tiles_list_epd, tiles_list_w
):
    assert_is_matrix(input_epd_grad)
    assert_is_matrix(input_epd)
    assert_is_matrix(output_sfd_grad)
    assert_is_vector(exp_bounds)
    assert_is_vector(exps_list)
    assert_is_tensor(weights, 3)
    assert_is_tensor(weights_grad, 3)

    assert tiles_list_sfd.shape[-1] == tiles_list_epd.shape[-1] == tiles_list_w.shape[-1] and \
        exps_list.numel() == tiles_list_sfd.shape[0] == tiles_list_epd.shape[0] == tiles_list_w.shape[0]

    num_features_in = weights.shape[1]
    num_features_out = weights.shape[2]
    num_local_experts = exp_bounds.numel() - 1

    # grid_0 for input_epd_grad
    grid_0 = lambda META: (triton.cdiv(exps_list.numel(), 1), \
                           triton.cdiv(num_features_in, META['BLOCK_SIZE_T']), )

    fused_sfd_to_epd_backward_condense_toks_kernel[grid_0](
        input_epd_grad,
        weights,
        output_sfd_grad,
        exps_list,
        tiles_list_sfd,
        tiles_list_epd,
        tiles_list_w,
        input_epd_grad.stride(0),
        input_epd_grad.stride(1),
        weights.stride(0),
        weights.stride(1),
        weights.stride(2),
        output_sfd_grad.stride(0),
        output_sfd_grad.stride(1),
        exps_list.stride(0),
        tiles_list_sfd.stride(0),
        tiles_list_sfd.stride(1),
        tiles_list_epd.stride(0),
        tiles_list_epd.stride(1),
        tiles_list_w.stride(0),
        tiles_list_w.stride(1),
        NUM_FEATURES_IN = num_features_in,
        NUM_FEATURES_OUT = num_features_out,
        BLOCK_SIZE_T = tiles_list_sfd.shape[-1],
    )

    # grid_1 for weights_grad
    grid_1 = lambda META: (triton.cdiv(num_features_in, META['BLOCK_SIZE_T']), \
                           triton.cdiv(num_features_out, META['BLOCK_SIZE_N']), )

    fused_sfd_to_epd_backward_condense_w_kernel[grid_1](
        weights_grad, 
        input_epd, 
        output_sfd_grad,
        exp_bounds,
        exps_list,
        tiles_list_sfd,
        tiles_list_epd,
        tiles_list_w,
        weights_grad.stride(0),
        weights_grad.stride(1),
        weights_grad.stride(2),
        input_epd.stride(0),
        input_epd.stride(1),
        output_sfd_grad.stride(0),
        output_sfd_grad.stride(1),
        exp_bounds.stride(0),
        exps_list.stride(0),
        tiles_list_sfd.stride(0),
        tiles_list_sfd.stride(1),
        tiles_list_epd.stride(0),
        tiles_list_epd.stride(1),
        tiles_list_w.stride(0),
        tiles_list_w.stride(1),
        NUM_EXPERTS = num_local_experts,
        NUM_TILES = exps_list.numel(),
        NUM_FEATURES_IN = num_features_in,
        NUM_FEATURES_OUT = num_features_out,
        BLOCK_SIZE_T = tiles_list_sfd.shape[-1],
    )

@triton.autotune(
    configs=[
        triton.Config({
            'BLOCK_SIZE_K': TritonConfig.BLOCK_K,
            'BLOCK_SIZE_N': TritonConfig.BLOCK_N,
            'GROUP_SIZE_T': TritonConfig.GROUP_T,
        }, num_stages=TritonConfig.NUM_STAGES, num_warps=TritonConfig.NUM_WARPS)
    ],
    key=['NUM_FEATURES_IN', 'NUM_FEATURES_OUT'],
)
@triton.jit
def epd_to_sfd_condense_kernel(
    output_sfd,  
    input_epd, 
    weights,  
    exps_list, 
    tiles_list_sfd, 
    tiles_list_epd, 
    tiles_list_w,
    output_sfd_stride_0,
    output_sfd_stride_1,  
    input_epd_stride_0,
    input_epd_stride_1, 
    weights_stride_0,
    weights_stride_1,
    weights_stride_2,  
    exps_list_stride_0,
    tiles_list_sfd_stride_0,
    tiles_list_sfd_stride_1,
    tiles_list_epd_stride_0,
    tiles_list_epd_stride_1,
    tiles_list_w_stride_0,
    tiles_list_w_stride_1,
    NUM_FEATURES_IN,
    NUM_FEATURES_OUT,
    GROUP_SIZE_T: tl.constexpr,
    BLOCK_SIZE_T: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    num_pid_m = tl.num_programs(0)
    num_pid_n = tl.num_programs(1)
    pid_out_feat, pid_m = tl.swizzle2d(pid_n, pid_m, num_pid_n, num_pid_m, GROUP_SIZE_T)

    pid_this_exp = tl.load(exps_list + pid_m * exps_list_stride_0)

    t_ids = tl.arange(0, BLOCK_SIZE_T)
    toks_epd_ids = tl.load(tiles_list_epd + pid_m * tiles_list_epd_stride_0 + t_ids[:] * tiles_list_epd_stride_1)
    toks_sfd_ids = tl.load(tiles_list_sfd + pid_m * tiles_list_sfd_stride_0 + t_ids[:] * tiles_list_sfd_stride_1)

    offs_k = tl.arange(0, BLOCK_SIZE_K)
    offs_out = (pid_out_feat * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N))
    
    mask_toks_epd_ids = toks_epd_ids[:, None] >= 0
    mask_offs_out = offs_out[None, :] < NUM_FEATURES_OUT

    toks_epd_ptrs = input_epd + toks_epd_ids[:, None] * input_epd_stride_0 + offs_k[None, :] * input_epd_stride_1
    w_ptrs = weights + pid_this_exp * weights_stride_0 + offs_k[:, None] * weights_stride_1 + offs_out[None, :] * weights_stride_2

    accumulator = tl.zeros((BLOCK_SIZE_T, BLOCK_SIZE_N), dtype=tl.float32)

    for k in range(0, tl.cdiv(NUM_FEATURES_IN, BLOCK_SIZE_K)):
        mask_tok_epd = mask_toks_epd_ids & (offs_k[None, :] < NUM_FEATURES_IN - k * BLOCK_SIZE_K)
        mask_w = (offs_k[:, None] < NUM_FEATURES_IN - k * BLOCK_SIZE_K) & mask_offs_out
    
        a = tl.load(toks_epd_ptrs, mask=mask_tok_epd, other=0.0)
        b = tl.load(w_ptrs, mask=mask_w, other=0.0)

        accumulator = tl.dot(a, b, accumulator)

        toks_epd_ptrs += BLOCK_SIZE_K * input_epd_stride_1
        w_ptrs += BLOCK_SIZE_K * weights_stride_1
    
    ew_vals = tl.load(tiles_list_w + pid_m * tiles_list_w_stride_0 + t_ids[:] * tiles_list_w_stride_1).to(tl.float32)

    c = ew_vals[:, None] * accumulator

    toks_sfd_ptrs = output_sfd + toks_sfd_ids[:, None] * output_sfd_stride_0 + offs_out[None, :] * output_sfd_stride_1
    mask_write = (toks_epd_ids[:, None] >= 0) & (offs_out[None, :] < NUM_FEATURES_OUT)

    tl.atomic_add(toks_sfd_ptrs, c, mask=mask_write)


def epd_to_sfd_condense(output_sfd, input_epd, weights, exps_list, tiles_list_sfd, tiles_list_epd, tiles_list_w):
    assert_is_matrix(output_sfd)
    assert_is_matrix(input_epd)
    assert_is_tensor(weights, 3)
    assert_is_vector(exps_list)
    assert_is_matrix(tiles_list_sfd)
    assert_is_matrix(tiles_list_epd)
    assert_is_matrix(tiles_list_w)

    assert tiles_list_sfd.shape[-1] == tiles_list_epd.shape[-1] == tiles_list_w.shape[-1] and \
        exps_list.numel() == tiles_list_sfd.shape[0] == tiles_list_epd.shape[0] == tiles_list_w.shape[0]

    num_features_in = weights.shape[1]
    num_features_out = weights.shape[2]

    grid = lambda META: (triton.cdiv(exps_list.numel(), 1), \
                         triton.cdiv(num_features_out, META['BLOCK_SIZE_N']))

    epd_to_sfd_condense_kernel[grid](
        output_sfd,  
        input_epd, 
        weights,  
        exps_list, 
        tiles_list_sfd, 
        tiles_list_epd, 
        tiles_list_w,
        output_sfd.stride(0),
        output_sfd.stride(1),  
        input_epd.stride(0),
        input_epd.stride(1), 
        weights.stride(0),
        weights.stride(1),
        weights.stride(2),  
        exps_list.stride(0),
        tiles_list_sfd.stride(0),
        tiles_list_sfd.stride(1),
        tiles_list_epd.stride(0),
        tiles_list_epd.stride(1),
        tiles_list_w.stride(0),
        tiles_list_w.stride(1),
        NUM_FEATURES_IN = num_features_in,
        NUM_FEATURES_OUT = num_features_out,
        BLOCK_SIZE_T = tiles_list_sfd.shape[-1],
    )


@triton.autotune(
    configs=[
        triton.Config({
            'BLOCK_SIZE_K': TritonConfig.BLOCK_K,
            'BLOCK_SIZE_N': TritonConfig.BLOCK_N,
            'GROUP_SIZE_T': TritonConfig.GROUP_T,
        }, num_stages=TritonConfig.NUM_STAGES, num_warps=TritonConfig.NUM_WARPS)
    ],
    key=['NUM_FEATURES_IN', 'NUM_FEATURES_OUT'],
)
@triton.jit
def fused_epd_to_sfd_backward_condense_toks_kernel(
    input_sfd_grad,
    weights,
    output_epd_grad,
    exps_list, 
    tiles_list_sfd, 
    tiles_list_epd,
    input_sfd_grad_stride_0,
    input_sfd_grad_stride_1,
    weights_stride_0,
    weights_stride_1,
    weights_stride_2,
    output_epd_grad_stride_0,
    output_epd_grad_stride_1,
    exps_list_stride_0, 
    tiles_list_sfd_stride_0,
    tiles_list_sfd_stride_1, 
    tiles_list_epd_stride_0,
    tiles_list_epd_stride_1,
    NUM_FEATURES_IN,
    NUM_FEATURES_OUT,
    BLOCK_SIZE_T: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    GROUP_SIZE_T: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    num_pid_m = tl.num_programs(0)
    num_pid_n = tl.num_programs(1)
    pid_in_feat, pid_m = tl.swizzle2d(pid_n, pid_m, num_pid_n, num_pid_m, GROUP_SIZE_T)

    pid_this_exp = tl.load(exps_list + pid_m * exps_list_stride_0)

    t_ids = tl.arange(0, BLOCK_SIZE_T)
    toks_epd_ids = tl.load(tiles_list_epd + pid_m * tiles_list_epd_stride_0 + t_ids[:] * tiles_list_epd_stride_1)
    toks_sfd_ids = tl.load(tiles_list_sfd + pid_m * tiles_list_sfd_stride_0 + t_ids[:] * tiles_list_sfd_stride_1)

    offs_out = tl.arange(0, BLOCK_SIZE_K)
    offs_in = (pid_in_feat * BLOCK_SIZE_T + tl.arange(0, BLOCK_SIZE_T))
    
    mask_offs_in = offs_in[:, None] < NUM_FEATURES_IN
    mask_toks_epd_ids = toks_epd_ids[:, None] >= 0

    toks_epd_ptrs = output_epd_grad + toks_epd_ids[:, None] * output_epd_grad_stride_0 + offs_out[None, :] * output_epd_grad_stride_1
    w_ptrs = weights + pid_this_exp * weights_stride_0 + offs_in[:, None] * weights_stride_1 + offs_out[None, :] * weights_stride_2

    accumulator = tl.zeros((BLOCK_SIZE_T, BLOCK_SIZE_T), dtype=tl.float32)
    
    for o in range(0, NUM_FEATURES_OUT, BLOCK_SIZE_K):
        mask_tok_epd = mask_toks_epd_ids & (offs_out[None, :] < NUM_FEATURES_OUT - o)
        mask_w = mask_offs_in & (offs_out[None, :] < NUM_FEATURES_OUT - o)
    
        a = tl.load(toks_epd_ptrs, mask=mask_tok_epd, other=0.0)
        b = tl.load(w_ptrs, mask=mask_w, other=0.0)

        accumulator = tl.dot(a, b.trans(1, 0), accumulator)
        
        toks_epd_ptrs += BLOCK_SIZE_K * output_epd_grad_stride_1
        w_ptrs += BLOCK_SIZE_K * weights_stride_2

    toks_sfd_ptrs = input_sfd_grad + toks_sfd_ids[:, None] * input_sfd_grad_stride_0 + offs_in[None, :] * input_sfd_grad_stride_1
    mask_write = (toks_epd_ids[:, None] >= 0) & (offs_in[None, :] < NUM_FEATURES_IN)

    tl.atomic_add(toks_sfd_ptrs, accumulator, mask=mask_write)

@triton.autotune(
    configs=[
        triton.Config({
            'BLOCK_SIZE_K': TritonConfig.BLOCK_K,
            'BLOCK_SIZE_N': TritonConfig.BLOCK_N,
            'GROUP_SIZE_T': TritonConfig.GROUP_T,
        }, num_stages=TritonConfig.NUM_STAGES, num_warps=TritonConfig.NUM_WARPS)
    ],
    key=['NUM_EXPERTS', 'NUM_TILES', 'NUM_FEATURES_IN', 'NUM_FEATURES_OUT'],
)
@triton.jit
def fused_epd_to_sfd_backward_condense_w_kernel(
    weights_grad,
    input_sfd,
    output_epd_grad,
    exp_bounds,
    exps_list, 
    tiles_list_sfd, 
    tiles_list_epd,
    weights_grad_stride_0,
    weights_grad_stride_1,
    weights_grad_stride_2,
    input_sfd_stride_0,
    input_sfd_stride_1,
    output_epd_grad_stride_0,
    output_epd_grad_stride_1,
    exp_bounds_stride_0,
    exps_list_stride_0, 
    tiles_list_sfd_stride_0,
    tiles_list_sfd_stride_1, 
    tiles_list_epd_stride_0,
    tiles_list_epd_stride_1,
    NUM_EXPERTS,
    NUM_TILES,
    NUM_FEATURES_IN,
    NUM_FEATURES_OUT,
    BLOCK_SIZE_T: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    GROUP_SIZE_T: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    num_pid_m = tl.num_programs(0)
    num_pid_n = tl.num_programs(1)
    pid_out_feat, pid_in_feat = tl.swizzle2d(pid_n, pid_m, num_pid_n, num_pid_m, GROUP_SIZE_T)

    offs_in = (pid_in_feat * BLOCK_SIZE_T + tl.arange(0, BLOCK_SIZE_T))
    offs_out = (pid_out_feat * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N))

    input_sfd = input_sfd + offs_in[None, :] * input_sfd_stride_1
    output_epd_grad = output_epd_grad + offs_out[None, :] * output_epd_grad_stride_1

    mask_offs_in = offs_in[None, :] < NUM_FEATURES_IN
    mask_offs_out = offs_out[None, :] < NUM_FEATURES_OUT

    t_ids = tl.arange(0, BLOCK_SIZE_K)

    accumulator = tl.zeros((BLOCK_SIZE_T, BLOCK_SIZE_N), dtype=tl.float32)

    for exp in range(0, NUM_EXPERTS):
        accumulator = tl.where(True, 0.0, accumulator)

        this_exp_start_tile = tl.load(exp_bounds + exp * exp_bounds_stride_0)
        this_exp_end_tile = tl.load(exp_bounds + (exp + 1) * exp_bounds_stride_0)

        for tile in range(this_exp_start_tile, this_exp_end_tile):
            for t in range(0, BLOCK_SIZE_T, BLOCK_SIZE_K):
                toks_epd_ids = tl.load(tiles_list_epd + tile * tiles_list_epd_stride_0 + (t + t_ids[:]) * tiles_list_epd_stride_1)
                toks_sfd_ids = tl.load(tiles_list_sfd + tile * tiles_list_sfd_stride_0 + (t + t_ids[:]) * tiles_list_sfd_stride_1)

                toks_in_sfd_ptrs = input_sfd + toks_sfd_ids[:, None] * input_sfd_stride_0            
                toks_out_epd_grad_ptrs = output_epd_grad + toks_epd_ids[:, None] * output_epd_grad_stride_0

                mask_in = (toks_epd_ids[:, None] >= 0) & mask_offs_in
                mask_out = (toks_epd_ids[:, None] >= 0) & mask_offs_out

                a = tl.load(toks_in_sfd_ptrs, mask=mask_in, other=0.0)
                b = tl.load(toks_out_epd_grad_ptrs, mask=mask_out, other=0.0)

                accumulator = tl.dot(a.trans(1, 0), b, accumulator)

        c = accumulator.to(weights_grad.dtype.element_ty)

        w_grad_ptrs = weights_grad + exp * weights_grad_stride_0 + offs_in[:, None] * weights_grad_stride_1 + offs_out[None, :] * weights_grad_stride_2
        mask_w_write = (offs_in[:, None] < NUM_FEATURES_IN) & (offs_out[None, :] < NUM_FEATURES_OUT)

        tl.store(w_grad_ptrs, c, mask=mask_w_write)


def fused_epd_to_sfd_backward_condense(
    input_sfd_grad, weights_grad, input_sfd, weights, output_epd_grad, 
    exp_bounds, exps_list, tiles_list_sfd, tiles_list_epd
):
    assert_is_matrix(input_sfd_grad)
    assert_is_matrix(input_sfd)
    assert_is_matrix(output_epd_grad)
    assert_is_tensor(weights_grad, 3)
    assert_is_tensor(weights, 3)
    assert_is_vector(exp_bounds)
    assert_is_vector(exps_list)
    assert_is_matrix(tiles_list_sfd)
    assert_is_matrix(tiles_list_epd)

    assert tiles_list_sfd.shape[-1] == tiles_list_epd.shape[-1] and \
        exps_list.numel() == tiles_list_sfd.shape[0] == tiles_list_epd.shape[0]

    num_local_experts = exp_bounds.numel() - 1
    num_features_in = weights.shape[1]
    num_features_out = weights.shape[2]

    # grid_0 for input_sfd_grad
    grid_0 = lambda META: (triton.cdiv(exps_list.numel(), 1), \
                           triton.cdiv(num_features_in, META['BLOCK_SIZE_T']), )

    fused_epd_to_sfd_backward_condense_toks_kernel[grid_0](
        input_sfd_grad,
        weights,
        output_epd_grad,
        exps_list, 
        tiles_list_sfd, 
        tiles_list_epd,
        input_sfd_grad.stride(0),
        input_sfd_grad.stride(1),
        weights.stride(0),
        weights.stride(1),
        weights.stride(2),
        output_epd_grad.stride(0),
        output_epd_grad.stride(1),
        exps_list.stride(0), 
        tiles_list_sfd.stride(0),
        tiles_list_sfd.stride(1), 
        tiles_list_epd.stride(0),
        tiles_list_epd.stride(1),
        NUM_FEATURES_IN = num_features_in,
        NUM_FEATURES_OUT = num_features_out,
        BLOCK_SIZE_T = tiles_list_sfd.shape[-1],
    )

    # grid_1 for weights_grad
    grid_1 = lambda META: (triton.cdiv(num_features_in, META['BLOCK_SIZE_T']), \
                           triton.cdiv(num_features_out, META['BLOCK_SIZE_N']), )

    fused_epd_to_sfd_backward_condense_w_kernel[grid_1](
        weights_grad,
        input_sfd,
        output_epd_grad,
        exp_bounds,
        exps_list, 
        tiles_list_sfd, 
        tiles_list_epd,
        weights_grad.stride(0),
        weights_grad.stride(1),
        weights_grad.stride(2),
        input_sfd.stride(0),
        input_sfd.stride(1),
        output_epd_grad.stride(0),
        output_epd_grad.stride(1),
        exp_bounds.stride(0),
        exps_list.stride(0), 
        tiles_list_sfd.stride(0),
        tiles_list_sfd.stride(1), 
        tiles_list_epd.stride(0),
        tiles_list_epd.stride(1),
        NUM_EXPERTS = num_local_experts,
        NUM_TILES = exps_list.numel(),
        NUM_FEATURES_IN = num_features_in,
        NUM_FEATURES_OUT = num_features_out,
        BLOCK_SIZE_T = tiles_list_sfd.shape[-1],
    )
