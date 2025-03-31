import torch
from typing import Any
from packaging import version

import occult.ops as ops
from occult import grouped_gemm_util as gg
from occult.layers import common, mpu
from occult.layers.arguments import Arguments, InitFn


def create_moe_expert_weights(
    args: Arguments,
    num_experts: int,
    ffn_hidden_size: int,
    hidden_size: int,
    init_method: InitFn,
):
    # Create the entire weight matrix such that the sampled weights will
    # not vary between data parallelism and expert model parallelism for
    # the same random seed.
    master_weights = torch.empty(
        num_experts,
        ffn_hidden_size,
        hidden_size,
        device=args.device,
        dtype=common.dtype(args),
    )
    init_method(master_weights)

    if not args.moe_expert_model_parallelism:
        return master_weights

    # Calculate the amount of sharding in each dimension.
    expert_sharding_degree = mpu.expert_sharding_degree(args)
    hidden_sharding_degree = mpu.hidden_sharding_degree(args)

    # Calculate the experts per rank.
    #
    # NOTE: We assign ranks to be expert parallel before going
    # tensor parallel.
    rank = mpu.get_expert_parallel_rank(args)
    expert_rank = rank % expert_sharding_degree
    num_experts_per_rank = num_experts // expert_sharding_degree
    start_expert = expert_rank * num_experts_per_rank
    end_expert = (expert_rank + 1) * num_experts_per_rank

    # Calculate the rows per rank.
    row_rank = rank // expert_sharding_degree
    num_rows_per_rank = ffn_hidden_size // hidden_sharding_degree
    start_row = row_rank * num_rows_per_rank
    end_row = (row_rank + 1) * num_rows_per_rank

    # Slice the weight matrix to get the chunk for this rank.
    with torch.no_grad():
        weights = master_weights[start_expert:end_expert, start_row:end_row]
    return weights

def create_dmoe_expert_weights(
    args: Arguments,
    num_experts: int,
    rows: int,
    columns: int,
    init_method: InitFn,
):
    weights = create_moe_expert_weights(
        args,
        num_experts,
        rows,
        columns,
        init_method,
    )
    return weights.view([-1, columns])

class ScaleGradient(torch.autograd.Function):

    @staticmethod
    @torch.amp.autocast_mode.custom_fwd(device_type='cuda')
    def forward(ctx: Any, x: torch.Tensor, scale: float):
        ctx.scale = scale
        return x

    @staticmethod
    @torch.amp.autocast_mode.custom_bwd(device_type='cuda')
    def backward(ctx: torch.Tensor, grad: torch.Tensor):
        return grad * ctx.scale, None


scale_gradient = ScaleGradient.apply

def resolve_dtensor(weight: torch.Tensor):
    if version.parse(torch.__version__) >= version.parse('2.0.0'):
        from torch.distributed._tensor import DTensor
        if isinstance(weight, DTensor):
            return weight.to_local()
    return weight

class SparseGLU(torch.nn.Module):

    def __init__(self, args: Arguments):
        super().__init__()

        self.args = args
        self._num_rows_per_rank = mpu.experts_per_rank(args) * mpu.features_per_rank(args)

        self.num_local_experts = mpu.experts_per_rank(args)
        self.num_ffn_hidden_size = mpu.features_per_rank(args)
        self.num_hidden_size = args.hidden_size

        self.w1 = torch.nn.Parameter(
            torch.empty(
                self._num_rows_per_rank,
                args.hidden_size,
                device=args.device,
                dtype=common.dtype(args),
            ),
        )
        self.w2 = torch.nn.Parameter(
            torch.empty(
                self._num_rows_per_rank,
                args.hidden_size,
                device=args.device,
                dtype=common.dtype(args),
            ),
        )

        with torch.no_grad():
            self.w1.copy_(
                create_dmoe_expert_weights(
                    args,
                    args.moe_num_experts,
                    args.ffn_hidden_size,
                    args.hidden_size,
                    args.init_method,
                ),
            )
            self.w2.copy_(
                create_dmoe_expert_weights(
                    args,
                    args.moe_num_experts,
                    args.ffn_hidden_size,
                    args.hidden_size,
                    args.output_layer_init_method,
                ),
            )

        self._should_set_parallelism_attribute = args.moe_expert_model_parallelism
        mpu.set_expert_model_parallel_attributes(
            self.w1,
            self._should_set_parallelism_attribute,
        )
        mpu.set_expert_model_parallel_attributes(
            self.w2,
            self._should_set_parallelism_attribute,
        )

        self.v1 = torch.nn.Parameter(
            torch.empty(
                self._num_rows_per_rank,
                args.hidden_size,
                device=args.device,
                dtype=common.dtype(args),
            ),
        )
        with torch.no_grad():
            self.v1.copy_(
                create_dmoe_expert_weights(
                    args,
                    args.moe_num_experts,
                    args.ffn_hidden_size,
                    args.hidden_size,
                    args.init_method,
                ),
            )

        mpu.set_expert_model_parallel_attributes(
            self.v1,
            self._should_set_parallelism_attribute,
        )

        self.gradient_scale = None
        if self.args.moe_expert_model_parallelism:
            self.gradient_scale = 1 / mpu.get_expert_parallel_world_size(self.args,)

    def scale_grad(self, w):
        if self.gradient_scale is None:
            return w
        return scale_gradient(w, self.gradient_scale)

    def forward(self, x, topo, param_1 = None):
        w1, v1, w2 = self.scale_grad(self.w1), self.scale_grad(self.v1,), self.scale_grad(self.w2)
        w1, v1, w2 = resolve_dtensor(w1), resolve_dtensor(v1,), resolve_dtensor(w2)
        w1, v1, w2 = w1.reshape(self.num_local_experts, self.num_ffn_hidden_size, self.num_hidden_size), \
                        v1.reshape(self.num_local_experts, self.num_ffn_hidden_size, self.num_hidden_size), \
                        w2.reshape(self.num_local_experts, self.num_ffn_hidden_size, self.num_hidden_size)
        
        tile_t = 128
        exps_list = []
        tiles_list_sfd = []
        tiles_list_epd = []
        tiles_list_w = []

        sfd_range = torch.arange(topo.shape[0], device=topo.device, dtype=topo.dtype)
        for e in range(topo.shape[1]):
            mask = topo[:, e] >= 0
            epd_tokens = topo[:, e][mask]
            sfd_tokens = sfd_range[mask]
            epd_w = param_1[:, e][mask]
            if (epd_tokens.numel() % tile_t != 0 or epd_tokens.numel() == 0):
                pad_ids = - torch.ones(tile_t - epd_tokens.numel() % tile_t, \
                    dtype=topo.dtype, device=topo.device)
                pad_ws = torch.zeros(tile_t - epd_tokens.numel() % tile_t, \
                    dtype=param_1.dtype, device=topo.device)
                epd_tokens = torch.cat((epd_tokens, pad_ids), dim=0)
                sfd_tokens = torch.cat((sfd_tokens, pad_ids), dim=0)
                epd_w = torch.cat((epd_w, pad_ws), dim=0)
            if (epd_tokens.numel() > 0):
                tiles_list_sfd.append(sfd_tokens.reshape(-1, tile_t))
                tiles_list_epd.append(epd_tokens.reshape(-1, tile_t))
                tiles_list_w.append(epd_w.reshape(-1, tile_t))
                exps_list.append((e * torch.ones(tiles_list_sfd[-1].shape[0], \
                    device=sfd_tokens.device)).to(torch.int16))

            exps_list = torch.cat(tuple(exps_list), dim=0)
            tiles_list_sfd = torch.cat(tuple(tiles_list_sfd), dim=0)
            tiles_list_epd = torch.cat(tuple(tiles_list_epd), dim=0)
            tiles_list_w = torch.cat(tuple(tiles_list_w), dim=0)

            x1, x2 = ops.fused_sfd_to_epd_condense(x, w1.permute(0, 2, 1), v1.permute(0, 2, 1), \
                    exps_list, tiles_list_sfd, tiles_list_epd)

            x1 = torch.mul(self.args.activation_fn(x1), x2)

            y = ops.epd_to_sfd_condense(x1, w2, x.shape[0], \
                    exps_list, tiles_list_sfd, tiles_list_epd, tiles_list_w)

            return y

