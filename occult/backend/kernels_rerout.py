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



# @triton.autotune(
#     configs=[
#         triton.Config({'BLOCK_SIZE': 8}, num_stages=1, num_warps=4),
#     ],
#     key=['NUM_EXPERTS'],
# )
# @triton.jit
# def re_routing_topk_kernel(

# ):


# def re_routing_topk(selected_experts, sorted_experts, local_experts, max_devices_per_tok):
#     assert_is_matrix(selected_experts)
#     assert_is_matrix(sorted_experts)
#     assert_is_matrix(local_experts)
    
#     assert selected_experts.shape[0] == sorted_experts.shape[0]
#     assert sorted_experts.shape[1] == local_experts.numel()
#     num_tokens, top_k = selected_experts.shape
#     num_global_experts = sorted_experts.shape[1]
#     num_devices, num_local_experts = local_experts.shape
    
    