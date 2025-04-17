from typing import Any, Optional, Tuple

# NOTE: Torch needs to be imported before the custom
# extensions. Otherwise libc10.so cannot be found.
import torch

from megablocks.backend import kernels_mm_condense

# NOTE: Does not support gradients.
class FusedSfd2EpdCondenseOp(torch.autograd.Function):

    @staticmethod
    def forward(ctx: Any, \
                input_sfd: torch.Tensor, \
                w: torch.Tensor, \
                v: torch.Tensor, \
                exp_bounds: torch.Tensor, \
                exps_list: torch.Tensor, \
                tiles_list_sfd: torch.Tensor, \
                tiles_list_epd: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:

        # assert w.shape[0] == (1 + torch.max(exps_list)).to(torch.int32).item() and \
        #     w.shape[1] == input_sfd.shape[1] and \
        #     w.shape[0] == v.shape[0] and \
        #     w.shape[1] == v.shape[1] and \
        #     w.shape[2] == v.shape[2]

        exp_bounds = torch.cat(
            (torch.zeros(1, dtype=torch.int32, device=exp_bounds.device), exp_bounds)
        ).contiguous()

        ctx.save_for_backward(exp_bounds, exps_list, tiles_list_sfd, tiles_list_epd, input_sfd, w, v)

        num_epd_tokens = tiles_list_epd.numel() - torch.sum(tiles_list_epd < 0).item()

        output_epd = torch.empty(num_epd_tokens, 2 * w.shape[2], \
            dtype=input_sfd.dtype, device=input_sfd.device)

        kernels_mm_condense.sfd_to_epd_condense(output_epd, input_sfd, torch.cat((w, v), dim=-1), \
            exps_list, tiles_list_sfd, tiles_list_epd)
        
        return torch.chunk(output_epd, 2, dim=-1)

        # output_epd_w = torch.empty(num_epd_tokens, w.shape[2], dtype=input_sfd.dtype, device=input_sfd.device)
        # output_epd_v = torch.empty(num_epd_tokens, v.shape[2], dtype=input_sfd.dtype, device=input_sfd.device)

        # kernels_mm_condense.sfd_to_epd_condense(output_epd_w, input_sfd, w, \
        #     exps_list, tiles_list_sfd, tiles_list_epd)
        
        # kernels_mm_condense.sfd_to_epd_condense(output_epd_v, input_sfd, v, \
        #     exps_list, tiles_list_sfd, tiles_list_epd)

        # return output_epd_w, output_epd_v

    @staticmethod
    def backward(ctx, output_epd_w_grad, output_epd_v_grad):
        # backward and merge
        exp_bounds, exps_list, tiles_list_sfd, tiles_list_epd, input_sfd, w, v = ctx.saved_tensors

        weights = torch.cat((w, v), dim=-1)

        num_sfd_tokens = input_sfd.shape[0]
        num_in_features = weights.shape[1]

        input_sfd_grad = torch.zeros(num_sfd_tokens, num_in_features, \
            dtype=torch.float32, device=output_epd_w_grad.device)
        weights_grad = torch.empty_like(weights)

        kernels_mm_condense.fused_epd_to_sfd_backward_condense(input_sfd_grad, weights_grad, \
            input_sfd, weights, torch.cat((output_epd_w_grad, output_epd_v_grad), dim=-1), \
            exp_bounds, exps_list, tiles_list_sfd, tiles_list_epd)

        w_grad, v_grad = torch.chunk(weights_grad, 2, dim=-1)

        return input_sfd_grad.to(output_epd_w_grad.dtype), w_grad, v_grad, None, None, None, None
        

# NOTE: Does not support gradients.
class Epd2SfdCondenseOp(torch.autograd.Function):

    @staticmethod
    def forward(ctx: Any, \
                input_epd: torch.Tensor, \
                weights: torch.Tensor, \
                num_sfd_tokens: int, \
                exp_bounds: torch.Tensor, \
                exps_list: torch.Tensor, \
                tiles_list_sfd: torch.Tensor, \
                tiles_list_epd: torch.Tensor, \
                tiles_list_w: torch.Tensor) -> torch.Tensor:
        
        # assert input_epd.shape[0] == tiles_list_epd.numel() - torch.sum(tiles_list_epd < 0).item() and \
        #     input_epd.shape[1] == weights.shape[1] and \
        #     weights.shape[0] == (1 + torch.max(exps_list)).to(torch.int32).item()

        exp_bounds = torch.cat(
            (torch.zeros(1, dtype=torch.int32, device=exp_bounds.device), exp_bounds)
        ).contiguous()

        ctx.save_for_backward(exp_bounds, exps_list, tiles_list_sfd, tiles_list_epd, tiles_list_w, input_epd, weights)

        output_sfd = torch.zeros(num_sfd_tokens, weights.shape[2], \
            dtype=torch.float32, device=input_epd.device)

        kernels_mm_condense.epd_to_sfd_condense(output_sfd, input_epd, weights, \
            exps_list, tiles_list_sfd, tiles_list_epd, tiles_list_w)

        return output_sfd.to(input_epd.dtype)

    @staticmethod
    def backward(ctx, output_sfd_grad):
        # backward and merge
        exp_bounds, exps_list, tiles_list_sfd, tiles_list_epd, tiles_list_w, input_epd, weights = ctx.saved_tensors

        num_epd_tokens = input_epd.shape[0]
        num_in_features = weights.shape[1]

        input_epd_grad = torch.empty(num_epd_tokens, num_in_features, \
            dtype=output_sfd_grad.dtype, device=output_sfd_grad.device)
        weights_grad = torch.empty_like(weights)

        kernels_mm_condense.fused_sfd_to_epd_backward_condense(input_epd_grad, weights_grad, \
            input_epd, weights, output_sfd_grad, exp_bounds, exps_list, tiles_list_sfd, tiles_list_epd, tiles_list_w)

        return input_epd_grad, weights_grad, None, None, None, None, None, None


fused_sfd_to_epd_condense = FusedSfd2EpdCondenseOp.apply
epd_to_sfd_condense = Epd2SfdCondenseOp.apply
