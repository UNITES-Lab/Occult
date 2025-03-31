import torch
import torch.distributed as dist
from typing import Optional, Tuple

import occult.ops as ops
from occult.layers.all_to_all import all_to_all
from occult.layers.arguments import Arguments
from occult.layers import common, mpu, router, dmlp_registry

_LOAD_BALANCING_LOSS = []


def save_load_balancing_loss(loss):
    global _LOAD_BALANCING_LOSS
    _LOAD_BALANCING_LOSS.append(loss)


def get_load_balancing_loss():
    global _LOAD_BALANCING_LOSS
    return _LOAD_BALANCING_LOSS


def clear_load_balancing_loss():
    global _LOAD_BALANCING_LOSS
    _LOAD_BALANCING_LOSS.clear()


def batched_load_balancing_loss(args: Arguments):
    if args.moe_loss_weight == 0:
        return 0.0

    tokens_per_expert, expert_scores = zip(*get_load_balancing_loss())
    num_layers_per_pipeline_stage = (args.num_layers // args.pipeline_model_parallel_size)
    if args.num_layers_per_virtual_pipeline_stage is not None:
        num_layers_per_pipeline_stage = args.num_layers_per_virtual_pipeline_stage

    if len(tokens_per_expert) != num_layers_per_pipeline_stage:
        raise ValueError(
            f'Expected {num_layers_per_pipeline_stage} token_per_experts '
            f'but found {len(tokens_per_expert)}.\nnum_layers = '
            f'{args.num_layers}\npipeline_model_parallel_size = '
            f'{args.pipeline_model_parallel_size}\n'
            'num_layers_per_virtual_pipeline_stage'
            f' = {args.num_layers_per_virtual_pipeline_stage}',
        )
    if len(expert_scores) != num_layers_per_pipeline_stage:
        raise ValueError(
            f'Expected {num_layers_per_pipeline_stage} expert_scores '
            f'but found {len(tokens_per_expert)}.\nnum_layers = '
            f'{args.num_layers}\npipeline_model_parallel_size = '
            f'{args.pipeline_model_parallel_size}\n'
            'num_layers_per_virtual_pipeline_stage'
            f' = {args.num_layers_per_virtual_pipeline_stage}',
        )

    # Verify the shape of the tokens_per_expert and expert_scores tensors.
    assert all((x.ndim == 1 and x.numel() == args.moe_num_experts for x in tokens_per_expert))

    tokens = expert_scores[0].shape[0]
    assert all(((x.ndim == 2 and x.shape[1] == args.moe_num_experts and x.shape[0] == tokens) for x in expert_scores))

    # Concatenate the contributions of each layer and convert to
    # the correct types and formats for the dot product.
    expert_scores = torch.cat(expert_scores, dim=1)
    if args.moe_lbl_in_fp32:
        expert_scores = expert_scores.float()
    if tokens != 0:
        expert_scores = expert_scores.mean(dim=0)
    else:
        expert_scores = expert_scores.sum(dim=0)
    tokens_per_expert = torch.cat(tokens_per_expert).to(expert_scores.dtype)

    expected_values = num_layers_per_pipeline_stage * args.moe_num_experts
    assert tokens_per_expert.numel() == expected_values
    assert expert_scores.numel() == expected_values

    # Calculate the total scale across all factors.
    #
    # loss_weight * num_experts / (num_layers * tokens * top_k)
    scale_numerator = (args.moe_num_experts * args.moe_loss_weight)
    scale_denominator = (args.num_layers * tokens * args.moe_top_k)
    scale = scale_numerator / scale_denominator
    return scale * torch.dot(tokens_per_expert, expert_scores)


class ParallelMLP(torch.nn.Module):

    def __init__(self, args: Arguments):
        super(ParallelMLP, self).__init__()
        self.args = args

        # Calculate the number of experts in total and the number of experts
        # owned by this rank.
        self.num_experts = args.moe_num_experts
        self.top_k = self.args.moe_top_k

        self.world_size = mpu.get_expert_parallel_world_size(self.args)
        self.local_rank = mpu.get_expert_parallel_rank(self.args)

        if self.world_size == 2:
            ep_config = args.ep_size_2
            table_devs_config = args.table_devices_2
        elif self.world_size == 3:
            ep_config = args.ep_size_3
            table_devs_config = args.table_devices_3
        elif self.world_size == 4:
            ep_config = args.ep_size_4
            table_devs_config = args.table_devices_4
        elif self.world_size == 5:
            ep_config = args.ep_size_5
            table_devs_config = args.table_devices_5
        elif self.world_size == 6:
            ep_config = args.ep_size_6
            table_devs_config = args.table_devices_6
        elif self.world_size == 8:
            ep_config = args.ep_size_8
            table_devs_config = args.table_devices_8
        elif self.world_size == 16:
            ep_config = args.ep_size_16
            table_devs_config = args.table_devices_16

        table_exps_config = args.table_experts

        self.local_expert_list = torch.cuda.ShortTensor(ep_config['layer_' + str(args.layer_idx)]["local_expert_lists"][self.local_rank])
        self.global_expert_list = torch.cuda.ShortTensor(ep_config['layer_' + str(args.layer_idx)]["global_expert_list"])

        self.table_exps = torch.cuda.ShortTensor(table_exps_config['layer_' + str(args.layer_idx)])
        self.table_devs = torch.cuda.ShortTensor(table_devs_config['layer_' + str(args.layer_idx)])

        self.bias: Optional[torch.Tensor]
        if self.args.bias:
            # Note that the output bias is not parallelized with expert
            # model parallelism.
            self.bias = torch.nn.Parameter(
                torch.empty(
                    args.hidden_size,
                    device=args.device,
                    dtype=common.dtype(args),
                ),
            )
            torch.nn.init.zeros_(self.bias)
        else:
            self.register_parameter('bias', None)

        self.forward_fn = self.parallel_forward_once

    def expert_capacity(self, tokens: int) -> int:
        world_size = mpu.get_expert_parallel_world_size(self.args)
        tokens_per_expert = (self.top_k * tokens * world_size / self.num_experts)
        return int(self.args.moe_capacity_factor * tokens_per_expert)

    def load_balancing_loss(self, tokens_per_expert: torch.Tensor, expert_scores: torch.Tensor):
        """Calculate the load balancing loss contribution."""
        assert len(expert_scores.size()) == 2
        tokens, num_experts = expert_scores.size()
        assert num_experts == self.num_experts
        assert len(tokens_per_expert.size()) == 1
        num_experts, = tokens_per_expert.size()
        assert num_experts == self.num_experts
        scale = self.num_experts / (tokens * self.top_k)
        return scale * torch.dot(
            tokens_per_expert.to(expert_scores.dtype),
            expert_scores.mean(dim=0),
        )

    def pre_dispatch(self, top_expert: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        output = ops.pre_dispatch(top_expert, self.global_expert_list, self.world_size)
        assert output is not None
        re_idx_mat, num_tokens_per_device = output

        return re_idx_mat, num_tokens_per_device

    def pre_dispatch_assign_re_idx(self,
                                   x: torch.Tensor, 
                                   te: torch.Tensor,
                                   ew: torch.Tensor,
                                   re_idx_mat: torch.Tensor) -> torch.Tensor:

        assert x.shape[0] == re_idx_mat.shape[0] and te.shape == ew.shape and x.shape[0] == te.shape[0]
        num_sfd_toks = torch.where(re_idx_mat > -1, 1.0, 0.0).to(torch.int32).sum().item()

        output = ops.pre_dispatch_assign_re_idx(x, te, ew, re_idx_mat, num_sfd_toks)
        assert output is not None
        x_sfd, te_sfd, ew_sfd = output

        return x_sfd, te_sfd, ew_sfd

    def post_dispatch(self,
                      summed_te_sfd_r: torch.Tensor,
                      summed_ew_sfd_r: torch.Tensor) -> torch.Tensor:

        assert summed_te_sfd_r.shape == summed_ew_sfd_r.shape

        output = ops.post_dispatch(summed_te_sfd_r, summed_ew_sfd_r, self.local_expert_list)
        assert output is not None
        re_idx_mat, re_idx_mat_w = output

        return re_idx_mat, re_idx_mat_w

    def parallel_forward_once(self, x: torch.Tensor, expert_weights: torch.Tensor, top_experts: torch.Tensor):
        orig_dtype = x.dtype

        if (common.dtype(self.args)):
            expert_weights = expert_weights.to(common.dtype(self.args))
            x = x.view(-1, x.shape[-1]).to(common.dtype(self.args))
        else:
            x = x.view(-1, x.shape[-1])
        top_experts = top_experts.to(torch.int16)
        
        with torch.no_grad():
            re_idx_mat_0, tokens_per_device = (self.pre_dispatch(top_experts))

            summed_tokens_per_device = torch.empty_like(tokens_per_device)
            tpd_handle = dist.all_to_all_single(
                summed_tokens_per_device,
                tokens_per_device,
                group=self.args.expert_parallel_group,
                async_op=True,
            )
 
        x_sfd, top_experts_sfd, expert_weights_sfd = self.pre_dispatch_assign_re_idx(x, \
            top_experts.reshape(-1, self.top_k), expert_weights, re_idx_mat_0)

        with torch.no_grad():
            tpd_handle.wait()
            summed_tokens_per_device_list = summed_tokens_per_device.tolist()
            tokens_per_device_list = tokens_per_device.tolist()

            summed_te_sfd, _ = all_to_all(
                top_experts_sfd.to(torch.int32),
                summed_tokens_per_device_list,
                tokens_per_device_list,
                self.args.expert_parallel_group,
            )

            summed_ew_sfd, _ = all_to_all(
                expert_weights_sfd,
                summed_tokens_per_device_list,
                tokens_per_device_list,
                self.args.expert_parallel_group,
            )

            re_idx_mat_1, re_idx_mat_w = self.post_dispatch(summed_te_sfd.to(torch.int16), summed_ew_sfd)

        summed_x_sfd, _ = all_to_all(
            x_sfd,
            summed_tokens_per_device_list,
            tokens_per_device_list,
            self.args.expert_parallel_group,
        )

        summed_x_sfd_output = self.expert_compute(
            summed_x_sfd,
            re_idx_mat_1, 
            re_idx_mat_w,
        )

        x, _ = all_to_all(
            summed_x_sfd_output,
            tokens_per_device_list,
            summed_tokens_per_device_list,
            self.args.expert_parallel_group,
        )

        x = ops.post_combine_merge_r(x, re_idx_mat_0)

        return x.to(orig_dtype), None

    def forward(self, x: torch.Tensor, scores: torch.Tensor, expert_weights: torch.Tensor, top_experts: torch.Tensor):
        in_shape = x.size()

        # Compute the experts.
        x, tokens_per_expert = self.forward_fn(x, expert_weights, top_experts)

        if self.training and self.args.moe_loss_weight > 0:
            save_load_balancing_loss((tokens_per_expert, scores))
        x = x.view(in_shape)
        if self.bias is not None:
            if self.args.return_bias:
                return x, self.bias
            return x + self.bias
        return x


class ParallelDroplessMLP(ParallelMLP):

    def __init__(self, args: Arguments):
        super(ParallelDroplessMLP, self).__init__(args)
        self.hidden_size = args.hidden_size
        self.ffn_hidden_size = mpu.features_per_rank(args)
        self.blocking = 128
        self.mlp = dmlp_registry.get(args)


    # For use in the base-class parallel_forward_once.
    def compact_mlp_compute(
        self,
        x,
        tokens_per_expert,
        indices,
        bin_ids,
        expert_weights,
        bins,
        expert_capacity,  # unused
        top_k,
    ):

        return self.mlp(x, tokens_per_expert, indices, bin_ids, bins, expert_capacity, expert_weights)

    def expert_compute(
        self,
        summed_x_sfd_r: torch.Tensor,
        re_idx_mat_1: torch.Tensor,
        re_idx_mat_w: torch.Tensor,
    ):

        return self.mlp(summed_x_sfd_r, re_idx_mat_1, re_idx_mat_w)

    def permute_and_compute(
        self,
        x,
        tokens_per_expert,
        indices,
        bin_ids,
        expert_weights,
        bins,
        expert_capacity,
        top_k,
    ):
        return self.compact_mlp_compute(
            x,
            tokens_per_expert,
            indices,
            bin_ids,
            expert_weights,
            bins,
            expert_capacity,
            top_k,
        )


class dMoE(torch.nn.Module):

    def __init__(self, args: Arguments):
        super(dMoE, self).__init__()

        # Token router.
        self.router = router.LearnedRouter(args)

        # Expert computation helper.
        self.experts = self._init_experts_mlp(args)

    def _init_experts_mlp(self, args: Arguments):
        return ParallelDroplessMLP(args)

    def collaboration_encourage(self, 
            scores: torch.Tensor,
            max_devices_per_tok: int,
            router_based: bool = True
    ):
        sorted_weights, sorted_experts = torch.sort(scores, descending=True, dim=1)
        local_experts = self.experts.global_expert_list.reshape(self.experts.world_size, -1)

        if router_based:
            dist, selected_exps = ops.re_routing_dist(sorted_weights, sorted_experts, \
                    local_experts, max_devices_per_tok, self.experts.top_k)
        else:
            dist, selected_exps = ops.sim_based_routing(sorted_weights, sorted_experts, \
                    local_experts, self.experts.table_exps, self.experts.table_devs, \
                            max_devices_per_tok, self.experts.top_k)

        return selected_exps, dist

    def forward(self, 
            x: torch.Tensor, 
            scores = None, 
            expert_weights = None, 
            top_experts = None
    ):
        # NOTE: If we're going to cast the activations to lower precision
        # do it before we permute the tokens to save bandwidth.
        x = common.cast_if_autocast_enabled(x)

        if (scores == None or expert_weights == None or top_experts == None):
            # Compute the expert scores and assignments.
            scores, expert_weights, top_experts = self.router(x)

        # Compute the experts.
        out = self.experts(x, scores, expert_weights, top_experts)

        return out
