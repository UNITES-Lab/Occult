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
        triton.Config({'BLOCK_SIZE': 2}, num_stages=1, num_warps=4),
    ],
    key=['NUM_EXPERTS'],
)
@triton.jit
def select_remove_insert_kernel(
    num_inner_clb, 
    num_outer_clb, 
    graph, 
    expert_placement, 
    num_inner_clb_stride_0,
    num_inner_clb_stride_1,
    num_outer_clb_stride_0,
    num_outer_clb_stride_1,
    graph_stride_0,
    graph_stride_1,
    expert_placement_stride_0,
    NUM_EXPERTS,
    NUM_EXPERTS_EPD: tl.constexpr,
    BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(axis=0)
    num_exp_chunks = tl.cdiv(NUM_EXPERTS, BLOCK_SIZE)
    pid_device    = pid  // num_exp_chunks
    pid_exp_chunk = pid  %  num_exp_chunks

    ## Load expert placement and select this expert
    offs_exps = tl.arange(0, NUM_EXPERTS_EPD)
    offs_exp_chunk = pid_exp_chunk * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    exp_place = tl.load(expert_placement + offs_exps[:] * expert_placement_stride_0, mask = offs_exps[:] < NUM_EXPERTS, other = -1)
    mask_pos = exp_place[:] == pid_device

    mask_clb_graph = ((mask_pos[:, None]) & (offs_exp_chunk[None, :] < NUM_EXPERTS))
    clb_graph = tl.where(mask_clb_graph, offs_exp_chunk[None, :], -1)
    exp_ids = tl.where(mask_pos, offs_exps, -2)

    ## Inner collaboration
    mask_inner = clb_graph[:, :, None] == exp_ids[None, None, :]
    mask_inner = tl.max(mask_inner, axis=2, keep_dims=False)
    clb_inner = tl.load(graph + offs_exps[:, None] * graph_stride_0 + offs_exp_chunk[None, :] * graph_stride_1, mask = mask_inner != 0, other = 0)
    clb_inner = tl.sum(clb_inner, axis=1, keep_dims=False)

    tl.atomic_add(num_inner_clb + pid_device * num_inner_clb_stride_0 + offs_exps[:] * num_inner_clb_stride_1, clb_inner, mask = offs_exps[:] < NUM_EXPERTS)

    ## Outer collaboration
    mask_outer = tl.where(mask_clb_graph, 1 - mask_inner, 0)
    clb_outer = tl.load(graph + offs_exps[:, None] * graph_stride_0 + offs_exp_chunk[None, :] * graph_stride_1, mask = mask_outer != 0, other = 0)
    clb_outer = tl.sum(clb_outer, axis=0, keep_dims=False)

    tl.store(num_outer_clb + pid_device * num_outer_clb_stride_0 + offs_exp_chunk[:] * num_outer_clb_stride_1, clb_outer, mask = offs_exp_chunk[:] < NUM_EXPERTS)

def select_remove_insert(num_inner_clb, num_outer_clb, graph, expert_placement, num_devices):
    assert_is_matrix(num_inner_clb)
    assert_is_matrix(num_outer_clb)
    assert_is_matrix(graph)
    assert_is_vector(expert_placement)

    num_experts = expert_placement.numel()
    num_experts_epd = 2 ** math.ceil(math.log2(num_experts))

    grid = lambda META: (triton.cdiv(num_devices, 1) * triton.cdiv(num_experts, META['BLOCK_SIZE']), )

    select_remove_insert_kernel[grid](
        num_inner_clb, 
        num_outer_clb, 
        graph, 
        expert_placement, 
        num_inner_clb.stride(0),
        num_inner_clb.stride(1),
        num_outer_clb.stride(0),
        num_outer_clb.stride(1),
        graph.stride(0),
        graph.stride(1),
        expert_placement.stride(0),
        NUM_EXPERTS = num_experts,
        NUM_EXPERTS_EPD = num_experts_epd
    )


@triton.jit
def select_pairs_kernel(
    exp_pairs, 
    val_pairs, 
    remove_ids_set, 
    insert_ids_set,
    insert_val_set,
    exp_pairs_stride_0,
    exp_pairs_stride_1,
    exp_pairs_stride_2,
    val_pairs_stride_0,
    val_pairs_stride_1,
    val_pairs_stride_2,
    remove_ids_set_stride_0,
    remove_ids_set_stride_1,
    insert_ids_set_stride_0,
    insert_ids_set_stride_1,
    insert_val_set_stride_0,
    insert_val_set_stride_1,
    NUM_DEVICES,
    NUM_REMOVE,
    NUM_INSERT,
    NUM_INSERT_EPD: tl.constexpr
):
    pid = tl.program_id(axis=0)
    pid_device_0 = (pid  // (NUM_DEVICES * NUM_REMOVE))
    pid_device_1 = (pid  %  (NUM_DEVICES * NUM_REMOVE))  // NUM_REMOVE
    pid_remove   = (pid  %  (NUM_DEVICES * NUM_REMOVE))  %  NUM_REMOVE

    # if (pid_device_0 != pid_device_1):
    offs_insert = tl.arange(0, NUM_INSERT_EPD)
    mask_insert = offs_insert[:] < NUM_INSERT
    ids_insert = tl.load(insert_ids_set + pid_device_1 * insert_ids_set_stride_0 + offs_insert[:] * insert_ids_set_stride_1, mask = mask_insert, other = -1)
    exp_remove = tl.load(remove_ids_set + pid_device_0 * remove_ids_set_stride_0 + pid_remove * remove_ids_set_stride_1)
    flag_insert = ids_insert == exp_remove
    if (tl.sum(flag_insert) == 1):
        idx_exp = tl.argmax(flag_insert, axis=0)
        val = tl.load(insert_val_set + pid_device_1 * insert_val_set_stride_0 + idx_exp * insert_val_set_stride_1)

        tl.store(exp_pairs + pid_device_0 * exp_pairs_stride_0 + pid_device_1 * exp_pairs_stride_1 + pid_remove * exp_pairs_stride_2, exp_remove)
        tl.store(val_pairs + pid_device_0 * val_pairs_stride_0 + pid_device_1 * val_pairs_stride_1 + pid_remove * val_pairs_stride_2, val)

@triton.jit
def generate_solution_kernel(
    ctr, 
    solutions, 
    avg_freq,
    exp_pairs, 
    val_pairs,
    ctr_stride_0,
    solutions_stride_0,
    solutions_stride_1,
    avg_freq_stride_0,
    exp_pairs_stride_0,
    exp_pairs_stride_1,
    exp_pairs_stride_2,
    val_pairs_stride_0,
    val_pairs_stride_1,
    val_pairs_stride_2,
    NUM_DEVICES,
    NUM_REMOVE,
    NUM_REMOVE_EPD: tl.constexpr
):
    pid = tl.program_id(axis=0)
    pid_device_0 = pid  // NUM_DEVICES
    pid_device_1 = pid  %  NUM_DEVICES

    offs_remove = tl.arange(0, NUM_REMOVE_EPD)
    mask_remove = offs_remove[:] < NUM_REMOVE

    if (pid_device_0 < pid_device_1):
        list_1 = tl.load(exp_pairs + pid_device_0 * exp_pairs_stride_0 + pid_device_1 * exp_pairs_stride_1 + offs_remove[:] * exp_pairs_stride_2, mask = mask_remove, other = -1)
        list_2 = tl.load(exp_pairs + pid_device_1 * exp_pairs_stride_0 + pid_device_0 * exp_pairs_stride_1 + offs_remove[:] * exp_pairs_stride_2, mask = mask_remove, other = -1)

        if (tl.max(list_1) >= 0) and (tl.max(list_2) >= 0):
            write_idx = tl.atomic_add(ctr, 1)

            val_list_1 = tl.load(val_pairs + pid_device_0 * val_pairs_stride_0 + pid_device_1 * val_pairs_stride_1 + offs_remove[:] * val_pairs_stride_2, mask = mask_remove, other = -1)
            val_list_2 = tl.load(val_pairs + pid_device_1 * val_pairs_stride_0 + pid_device_0 * val_pairs_stride_1 + offs_remove[:] * val_pairs_stride_2, mask = mask_remove, other = -1)

            exp_0 = tl.sum(list_1 * (offs_remove == tl.argmax(val_list_1, axis=0)))
            exp_1 = tl.sum(list_2 * (offs_remove == tl.argmax(val_list_2, axis=0)))

            tl.store(solutions + write_idx * solutions_stride_0 + 0 * solutions_stride_1, pid_device_0)
            tl.store(solutions + write_idx * solutions_stride_0 + 1 * solutions_stride_1, pid_device_1)
            tl.store(solutions + write_idx * solutions_stride_0 + 2 * solutions_stride_1, exp_0)
            tl.store(solutions + write_idx * solutions_stride_0 + 3 * solutions_stride_1, exp_1)
            tl.store(avg_freq + write_idx * avg_freq_stride_0, (tl.max(val_list_1) + tl.max(val_list_2)) / 2)


def select_pairs(exp_pairs, val_pairs, ctr, solutions, avg_freq, remove_ids_set, insert_ids_set, insert_val_set):
    assert_is_tensor(exp_pairs, 3)
    assert_is_tensor(val_pairs, 3)
    assert_is_matrix(remove_ids_set)
    assert_is_matrix(insert_ids_set)
    assert_is_matrix(insert_val_set)
    assert_is_matrix(solutions)
    assert_is_vector(avg_freq)
    assert_is_vector(ctr)

    num_devices = insert_val_set.shape[0]
    num_remove = remove_ids_set.shape[1]
    num_remove_epd = 2 ** math.ceil(math.log2(num_remove))
    num_insert = insert_val_set.shape[1]
    num_insert_epd = 2 ** math.ceil(math.log2(num_insert))

    grid_0 = lambda META: (triton.cdiv(num_devices * num_devices * num_remove, 1), )

    select_pairs_kernel[grid_0](
        exp_pairs, 
        val_pairs, 
        remove_ids_set, 
        insert_ids_set,
        insert_val_set,
        exp_pairs.stride(0),
        exp_pairs.stride(1),
        exp_pairs.stride(2),
        val_pairs.stride(0),
        val_pairs.stride(1),
        val_pairs.stride(2),
        remove_ids_set.stride(0),
        remove_ids_set.stride(1),
        insert_ids_set.stride(0),
        insert_ids_set.stride(1),
        insert_val_set.stride(0),
        insert_val_set.stride(1),
        NUM_DEVICES = num_devices,
        NUM_REMOVE = num_remove,
        NUM_INSERT = num_insert,
        NUM_INSERT_EPD = num_insert_epd,
    )

    # print(exp_pairs.max().item(), exp_pairs.min().item())

    grid_1 = lambda META: (triton.cdiv(num_devices * num_devices, 1), )

    generate_solution_kernel[grid_1](
        ctr, 
        solutions, 
        avg_freq,
        exp_pairs, 
        val_pairs,
        ctr.stride(0),
        solutions.stride(0),
        solutions.stride(1),
        avg_freq.stride(0),
        exp_pairs.stride(0),
        exp_pairs.stride(1),
        exp_pairs.stride(2),
        val_pairs.stride(0),
        val_pairs.stride(1),
        val_pairs.stride(2),
        NUM_DEVICES = num_devices,
        NUM_REMOVE = num_remove,
        NUM_REMOVE_EPD = num_remove_epd,
    )

@triton.autotune(
    configs=[
        triton.Config({'BLOCK_SIZE': 16}, num_stages=1, num_warps=4),
    ],
    key=['num_tokens'],
)
@triton.jit
def routing_counter_kernel(
    num_devices_per_token, 
    num_tokens_per_device, 
    device_vec_per_token,
    te, 
    global_expert_placement,
    num_devices_per_token_stride_0,
    num_tokens_per_device_stride_0, 
    device_vec_per_token_stride_0,
    device_vec_per_token_stride_1,
    te_stride_0,
    te_stride_1, 
    global_expert_placement_stride_0,
    num_tokens,
    top_k,
    num_devices,
    num_experts,
    num_experts_per_device,
    topk_epd: tl.constexpr,
    num_devices_epd: tl.constexpr,
    num_experts_epd: tl.constexpr,
    BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(axis=0)

    pid_tok = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    pid_topk = tl.arange(0, topk_epd)
    pid_device = tl.arange(0, num_devices_epd)
    pid_experts = tl.arange(0, num_experts_epd)

    mask_te = (pid_tok[:, None] < num_tokens) & (pid_topk[None, :] < top_k)
    te_tile = tl.load(te + pid_tok[:, None] * te_stride_0 + pid_topk[None, :] * te_stride_1, \
                      mask = mask_te, other = -1)
    
    exp_place = tl.load(global_expert_placement + pid_experts[:] * global_expert_placement_stride_0,
                        mask = pid_experts[:] < num_experts, other = -2)

    mask_device = te_tile[:, :, None] == exp_place[None, None, :]
    tok_devices = tl.argmax(mask_device, axis=2, keep_dims=False)
    tok_devices = tok_devices // num_experts_per_device

    mask_device_2 = tok_devices[:, :, None] == pid_device[None, None, :]

    devices_per_tok = tl.max(mask_device_2, axis=1, keep_dims=False)
    num_devices_per_tok = tl.sum(devices_per_tok, axis=1, keep_dims=False)
    num_toks_per_device = tl.sum(devices_per_tok, axis=0, keep_dims=False)

    tl.store(device_vec_per_token + pid_tok[:, None] * device_vec_per_token_stride_0 + pid_topk[None, :] * device_vec_per_token_stride_1, \
             tok_devices, mask = (pid_tok[:, None] < num_tokens) & (pid_topk[None, :] < top_k))
    tl.store(num_devices_per_token + pid_tok[:] * num_devices_per_token_stride_0, num_devices_per_tok, mask = pid_tok[:] < num_tokens)
    tl.atomic_add(num_tokens_per_device + pid_device[:] * num_tokens_per_device_stride_0, num_toks_per_device, mask = pid_device[:] < num_devices)


def routing_counter(num_devices_per_token, num_tokens_per_device, device_vec_per_token, \
                    te, global_expert_placement, num_devices):
    assert_is_vector(num_devices_per_token)
    assert_is_vector(num_tokens_per_device)
    assert_is_matrix(te)
    assert_is_matrix(device_vec_per_token)
    assert_is_vector(global_expert_placement)

    num_tokens = te.shape[0]
    top_k = te.shape[1]
    num_experts = global_expert_placement.shape[0]
    num_experts_per_device = num_experts // num_devices

    topk_epd = 2 ** math.ceil(math.log2(top_k))
    num_devices_epd = 2 ** math.ceil(math.log2(num_devices))
    num_experts_epd = 2 ** math.ceil(math.log2(num_experts))

    grid = lambda META: (triton.cdiv(num_tokens, META['BLOCK_SIZE']), )

    routing_counter_kernel[grid](
        num_devices_per_token, 
        num_tokens_per_device, 
        device_vec_per_token,
        te, 
        global_expert_placement,
        num_devices_per_token.stride(0), 
        num_tokens_per_device.stride(0), 
        device_vec_per_token.stride(0),
        device_vec_per_token.stride(1),
        te.stride(0),
        te.stride(1), 
        global_expert_placement.stride(0),
        num_tokens,
        top_k,
        num_devices,
        num_experts,
        num_experts_per_device,
        topk_epd,
        num_devices_epd,
        num_experts_epd
    )

@triton.autotune(
    configs=[
        triton.Config({'BLOCK_SIZE': 16}, num_stages=1, num_warps=4),
    ],
    key=['num_tokens'],
)
@triton.jit
def count_freq_kernel(
    top_freq, 
    whole_freq, 
    te,
    top_freq_stride_0,
    whole_freq_stride_0, 
    te_stride_0,
    te_stride_1,
    num_tokens,
    num_experts,
    top_k,
    num_experts_epd: tl.constexpr,
    topk_epd: tl.constexpr,
    BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(axis=0)

    pid_tok = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    pid_topk = tl.arange(0, topk_epd)
    pid_experts = tl.arange(0, num_experts_epd)

    mask_te = (pid_tok[:, None] < num_tokens) & (pid_topk[None, :] < top_k)
    te_tile = tl.load(te + pid_tok[:, None] * te_stride_0 + pid_topk[None, :] * te_stride_1, \
                      mask = mask_te, other = -1)
    t1_tile = tl.load(te + pid_tok[:] * te_stride_0, mask = pid_tok[:] < num_tokens, other = -1)

    mask_whole = te_tile[:, :, None] == pid_experts[None, None, :]
    mask_top_1 = t1_tile[:, None] == pid_experts[None, :]

    count_whole = tl.sum(mask_whole, axis=0, keep_dims=False)
    count_whole = tl.sum(count_whole, axis=0, keep_dims=False)
    count_top_1 = tl.sum(mask_top_1, axis=0, keep_dims=False)

    tl.atomic_add(top_freq + pid_experts[:] * top_freq_stride_0, count_top_1, mask = pid_experts[:] < num_experts)
    tl.atomic_add(whole_freq + pid_experts[:] * whole_freq_stride_0, count_whole, mask = pid_experts[:] < num_experts)

def count_freq(top_freq, whole_freq, te):
    assert_is_matrix(te)
    assert_is_vector(top_freq)
    assert_is_vector(whole_freq)

    num_experts = top_freq.numel()
    num_tokens, top_k = te.shape

    topk_epd = 2 ** math.ceil(math.log2(top_k))
    num_experts_epd = 2 ** math.ceil(math.log2(num_experts))

    grid = lambda META: (triton.cdiv(num_tokens, META['BLOCK_SIZE']), )

    count_freq_kernel[grid](
        top_freq, 
        whole_freq, 
        te,
        top_freq.stride(0),
        whole_freq.stride(0), 
        te.stride(0),
        te.stride(1),
        num_tokens,
        num_experts,
        top_k,
        num_experts_epd,
        topk_epd
    )