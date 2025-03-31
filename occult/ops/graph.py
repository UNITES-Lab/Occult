import torch
from typing import Any
from occult.backend import kernels_graph, kernels_rout

try:
    import occult_ops as ops  # type: ignore
except ModuleNotFoundError as e:
    raise ModuleNotFoundError("No module named 'occult_ops'.") from e


class BuildGraphOp(torch.autograd.Function):

    @staticmethod
    def forward(ctx: Any, \
                te: torch.Tensor, \
                num_experts: int) -> torch.Tensor:
        
        num_tokens, top_k = te.shape[0], te.shape[1]
        graph = torch.zeros(num_experts * num_experts, dtype=torch.int32, device=te.device)

        ops.build_collaborate_graph(graph, te.to(torch.int16).flatten(), num_tokens, top_k, num_experts)

        return graph.reshape(num_experts, num_experts)
    
class SelectGraphOp(torch.autograd.Function):

    @staticmethod
    def forward(ctx: Any, \
                graph: torch.Tensor, \
                expert_placement: torch.Tensor, \
                num_devices: int, num_remove: int, num_insert: int):

        assert num_devices == torch.max(expert_placement).item() + 1

        expert_placement_epd = expert_placement.repeat(num_devices, 1)
        mask_ep = torch.arange(num_devices).view(-1, 1).repeat(1, expert_placement.numel()).to(graph.device)

        num_experts_per_device = torch.sum(expert_placement_epd == mask_ep, dim=1, keepdim=False).view(-1, 1)
        num_inner_clb = torch.zeros(num_devices, expert_placement.numel(), dtype=torch.int32, device=graph.device)
        num_outer_clb = torch.zeros(num_devices, expert_placement.numel(), dtype=torch.int32, device=graph.device)

        kernels_graph.select_remove_insert(num_inner_clb, num_outer_clb, graph, expert_placement, num_devices)

        return num_inner_clb / (num_experts_per_device - 1), num_outer_clb / num_experts_per_device

class SelectPairsOp(torch.autograd.Function):

    @staticmethod
    def forward(ctx: Any, \
                remove_ids_set: torch.Tensor, \
                insert_ids_set: torch.Tensor, \
                insert_val_set: torch.Tensor):

        assert insert_ids_set.shape == insert_val_set.shape and remove_ids_set.shape[0] == insert_val_set.shape[0]

        num_devices = insert_val_set.shape[0]
        num_remove = remove_ids_set.shape[1]

        # exp_pairs has zero diagonal and both triangles are used.
        exp_pairs = - torch.ones(num_devices, num_devices, num_remove, dtype=torch.int32, device=remove_ids_set.device)
        # val_pairs has zero diagonal and both triangles are used.
        val_pairs = - torch.ones(num_devices, num_devices, num_remove, dtype=torch.float32, device=remove_ids_set.device)

        ctr = torch.zeros(1, dtype=torch.int32, device=remove_ids_set.device)
        # (device_0, device_1, exp_0, exp_1)
        solutions = torch.zeros((num_devices * num_devices - num_devices) // 2, 4, dtype=torch.int32, device=remove_ids_set.device)
        avg_freq  = torch.zeros((num_devices * num_devices - num_devices) // 2, dtype=torch.float32, device=remove_ids_set.device)

        kernels_graph.select_pairs(exp_pairs, val_pairs, ctr, solutions, avg_freq, remove_ids_set, insert_ids_set, insert_val_set)

        return exp_pairs, val_pairs, ctr, solutions, avg_freq

class CountDevicesOp(torch.autograd.Function):

    @staticmethod
    def forward(ctx: Any, \
                te: torch.Tensor, \
                expert_placement: torch.Tensor, \
                global_expert_placement: torch.Tensor):

        num_tokens, topk = te.shape
        num_devices, num_experts_per_device = expert_placement.shape
        assert global_expert_placement.shape[0] == num_devices * num_experts_per_device

        num_devices_per_token = torch.zeros(num_tokens, dtype=torch.int32, device=te.device)
        num_tokens_per_device = torch.zeros(num_devices, dtype=torch.int32, device=te.device)
        device_vec_per_token = torch.zeros(num_tokens, topk, dtype=torch.int32, device=te.device)

        kernels_graph.routing_counter(num_devices_per_token, num_tokens_per_device, device_vec_per_token, \
                                      te.to(torch.int32), global_expert_placement.to(torch.int32), num_devices)

        return num_devices_per_token, num_tokens_per_device, device_vec_per_token

class CountFreqOp(torch.autograd.Function):

    @staticmethod
    def forward(ctx: Any, \
                te: torch.Tensor, num_experts: int):

        num_tokens, topk = te.shape

        top_freq = torch.zeros(num_experts, dtype=torch.int32, device=te.device)
        whole_freq = torch.zeros(num_experts, dtype=torch.int32, device=te.device)

        kernels_graph.count_freq(top_freq, whole_freq, te.to(torch.int32))

        return top_freq, whole_freq

class ReRoutTopkDistOp(torch.autograd.Function):
    
    @staticmethod
    def forward(ctx: Any, \
                unsorted_weights: torch.Tensor, \
                sorted_experts: torch.Tensor, \
                local_experts: torch.Tensor, \
                max_devices_per_tok: int, \
                top_k: int):

        assert sorted_experts.shape[0] == unsorted_weights.shape[0] and max_devices_per_tok >= 1
        
        num_tokens, num_experts = sorted_experts.shape[0], sorted_experts.shape[1]
        selected_experts = torch.empty(num_tokens * top_k, dtype=torch.int16, device=sorted_experts.device)
        weights_distribution = torch.zeros(num_tokens * num_experts, dtype=torch.bfloat16, device=unsorted_weights.device, requires_grad=False)

        ops.rerouting_topk(selected_experts, \
                sorted_experts.flatten().to(torch.int16), local_experts.flatten().to(torch.int16), \
                local_experts.shape[0], local_experts.shape[1], max_devices_per_tok, num_tokens, num_experts, top_k)

        ops.rerouting_dist(weights_distribution, unsorted_weights.flatten().to(torch.bfloat16), \
                selected_experts, sorted_experts.flatten().to(torch.int16), \
                max_devices_per_tok, num_tokens, num_experts, top_k)
        
        return selected_experts.reshape(num_tokens, top_k).to(sorted_experts.dtype), \
                weights_distribution.reshape(num_tokens, num_experts).to(unsorted_weights.dtype)

class ReRoutTopkOp(torch.autograd.Function):
    
    @staticmethod
    def forward(ctx: Any, \
                sorted_experts: torch.Tensor, \
                local_experts: torch.Tensor, \
                max_devices_per_tok: int, \
                top_k: int):

        assert max_devices_per_tok >= 1

        num_tokens, num_experts = sorted_experts.shape[0], sorted_experts.shape[1]
        selected_experts = torch.empty(num_tokens * top_k, dtype=torch.int16, device=sorted_experts.device)

        ops.rerouting_topk(selected_experts, sorted_experts.flatten().to(torch.int16), local_experts.flatten().to(torch.int16), \
                      local_experts.shape[0], local_experts.shape[1], max_devices_per_tok, num_tokens, num_experts, top_k)
        
        return selected_experts.reshape(num_tokens, top_k).to(sorted_experts.dtype)

class ReRoutingTopKOp(torch.autograd.Function):

    @staticmethod
    def forward(ctx: Any, \
                sorted_experts: torch.Tensor, \
                local_experts: torch.Tensor, \
                max_devices_per_token: int, \
                top_k: int):

        assert sorted_experts.shape[1] == local_experts.numel()

        # First identify the device for each expert
        placement = torch.zeros_like(sorted_experts, dtype=torch.int16, device=sorted_experts.device)
        kernels_rout.identify_device(placement, sorted_experts, local_experts)

        # Process the top-k routed experts
        topk_devices_0 = placement[:, :top_k].reshape(-1, 1, top_k).repeat(1, top_k, 1)
        topk_devices_1 = placement[:, :top_k].reshape(-1, top_k, 1).repeat(1, 1, top_k)
        topk_mask = topk_devices_1 == topk_devices_0

        cum_topk_mask = torch.tril(topk_mask).cumsum(dim=2)[:, :, -1]

        qualified_devices = - torch.ones(sorted_experts.shape[0], max_devices_per_token, dtype=torch.int16, device=sorted_experts.device)
        kernels_rout.get_qualified_devices(qualified_devices, cum_topk_mask, placement)

        selected_exps = - torch.ones(sorted_experts.shape[0], top_k, dtype=torch.int16, device=sorted_experts.device)
        selected_ids = - torch.ones(sorted_experts.shape[0], top_k, dtype=torch.int16, device=sorted_experts.device)
        kernels_rout.rerouting_topk(selected_exps, selected_ids, placement, sorted_experts, qualified_devices)

        return selected_exps


class ReRoutingDistOp(torch.autograd.Function):

    @staticmethod
    def forward(ctx: Any, \
                sorted_weights: torch.Tensor, \
                sorted_experts: torch.Tensor, \
                local_experts: torch.Tensor, \
                max_devices_per_token: int, \
                top_k: int):

        assert sorted_experts.shape[1] == local_experts.numel()

        # First identify the device for each expert
        placement = torch.zeros_like(sorted_experts, dtype=torch.int16, device=sorted_experts.device)
        kernels_rout.identify_device(placement, sorted_experts, local_experts)

        # Process the top-k routed experts
        topk_devices_0 = placement[:, :top_k].reshape(-1, 1, top_k).repeat(1, top_k, 1)
        topk_devices_1 = placement[:, :top_k].reshape(-1, top_k, 1).repeat(1, 1, top_k)
        topk_mask = topk_devices_1 == topk_devices_0

        cum_topk_mask = torch.tril(topk_mask).cumsum(dim=2)[:, :, -1]

        qualified_devices = - torch.ones(sorted_experts.shape[0], max_devices_per_token, dtype=torch.int16, device=sorted_experts.device)
        kernels_rout.get_qualified_devices(qualified_devices, cum_topk_mask, placement)

        selected_exps = - torch.ones(sorted_experts.shape[0], top_k, dtype=torch.int16, device=sorted_experts.device)
        selected_ids = - torch.ones(sorted_experts.shape[0], top_k, dtype=torch.int16, device=sorted_experts.device)
        kernels_rout.rerouting_topk(selected_exps, selected_ids, placement, sorted_experts, qualified_devices)

        shuffled_ids = - torch.ones_like(sorted_experts, dtype=torch.int16, device=sorted_experts.device)
        kernels_rout.shuffle_indices(shuffled_ids, selected_ids)

        dist = torch.zeros_like(sorted_weights)
        kernels_rout.rerouting_dist(dist, sorted_weights, sorted_experts, shuffled_ids)

        assert shuffled_ids.sum().item() == sorted_experts.sum().item()

        return dist, selected_exps


class SimBasedRouting(torch.autograd.Function):

    @staticmethod
    def forward(ctx: Any, \
                sorted_weights: torch.Tensor, \
                sorted_experts: torch.Tensor, \
                local_experts: torch.Tensor, \
                tab_experts: torch.Tensor, \
                tab_placement: torch.Tensor, \
                max_devices_per_token: int, \
                top_k: int):

        # tab_experts and tab_placement should have the same shape
        # the 1st dim should be expert 0,1,2... , not grouped by device placement

        assert sorted_experts.shape[1] == local_experts.numel() and tab_experts.shape == tab_placement.shape

        # First identify the device for each expert
        placement = torch.zeros_like(sorted_experts, dtype=torch.int16, device=sorted_experts.device)
        kernels_rout.identify_device(placement, sorted_experts, local_experts)

        # Process the top-k routed experts
        topk_devices_0 = placement[:, :top_k].reshape(-1, 1, top_k).repeat(1, top_k, 1)
        topk_devices_1 = placement[:, :top_k].reshape(-1, top_k, 1).repeat(1, 1, top_k)
        topk_mask = topk_devices_1 == topk_devices_0

        cum_topk_mask = torch.tril(topk_mask).cumsum(dim=2)[:, :, -1]

        qualified_devices = - torch.ones(sorted_experts.shape[0], max_devices_per_token, dtype=torch.int16, device=sorted_experts.device)
        kernels_rout.get_qualified_devices(qualified_devices, cum_topk_mask, placement)

        selected_exps = - torch.ones(sorted_experts.shape[0], top_k, dtype=torch.int16, device=sorted_experts.device)
        kernels_rout.sim_based_routing(selected_exps, sorted_experts, placement, qualified_devices, tab_experts, tab_placement)

        # Identify the indices of the top experts in the sorted_experts
        selected_ids = - torch.ones(sorted_experts.shape[0], top_k, dtype=torch.int16, device=sorted_experts.device)
        kernels_rout.identify_ids_from_sorted_exps(selected_ids, selected_exps, sorted_experts)

        shuffled_ids = - torch.ones_like(sorted_experts, dtype=torch.int16, device=sorted_experts.device)
        kernels_rout.shuffle_indices_sim_based(shuffled_ids, selected_ids)

        dist = torch.zeros_like(sorted_weights)
        kernels_rout.rerouting_dist(dist, sorted_weights, sorted_experts, shuffled_ids)

        return dist, selected_exps

build_graph = BuildGraphOp.apply
select_graph = SelectGraphOp.apply
select_pairs = SelectPairsOp.apply
count_devices = CountDevicesOp.apply
count_freq = CountFreqOp.apply
re_routing_top_k = ReRoutingTopKOp.apply
re_routing_dist = ReRoutingDistOp.apply
sim_based_routing = SimBasedRouting.apply
