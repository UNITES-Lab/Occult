import torch
from typing import Any
from occult.backend import kernels_mm

class Sfd2EpdMMROp(torch.autograd.Function):

    @staticmethod
    def forward(ctx: Any, \
                input_sfd: torch.Tensor, \
                weights: torch.Tensor, \
                re_idx_mat: torch.Tensor) -> torch.Tensor:

        assert weights.shape[0] == re_idx_mat.shape[1] and \
            weights.shape[1] == input_sfd.shape[1] and \
            input_sfd.shape[0] == re_idx_mat.shape[0]

        ctx.save_for_backward(re_idx_mat, input_sfd, weights)

        num_epd_tokens = re_idx_mat.numel() - torch.sum(re_idx_mat < 0).item()

        output_epd = torch.empty(num_epd_tokens, weights.shape[2], \
            dtype=input_sfd.dtype, device=input_sfd.device)

        kernels_mm.sfd_to_epd_mm_r(output_epd, input_sfd, weights, re_idx_mat)
        
        return output_epd

    @staticmethod
    def backward(ctx, output_epd_grad):
        # backward and merge
        re_idx_mat, input_sfd, weights = ctx.saved_tensors

        num_sfd_tokens = re_idx_mat.shape[0]
        num_in_features = weights.shape[1]

        input_sfd_grad = torch.zeros(num_sfd_tokens, num_in_features, \
            dtype=torch.float32, device=output_epd_grad.device)

        weights_grad = torch.empty_like(weights)

        kernels_mm.fused_epd_to_sfd_backward_r(input_sfd_grad, weights_grad, \
            input_sfd, weights, output_epd_grad, re_idx_mat)

        return input_sfd_grad.to(output_epd_grad.dtype), weights_grad, None


class Epd2SfdMMROp(torch.autograd.Function):

    @staticmethod
    def forward(ctx: Any, \
                input_epd: torch.Tensor, \
                weights: torch.Tensor, \
                re_idx_mat: torch.Tensor, \
                re_idx_mat_w: torch.Tensor) -> torch.Tensor:

        num_epd_tokens = input_epd.shape[0]
        num_sfd_tokens = re_idx_mat.shape[0]
        num_local_experts = weights.shape[0]
        
        assert re_idx_mat.shape == re_idx_mat_w.shape and \
            input_epd.shape[1] == weights.shape[1] and \
            re_idx_mat.shape[1] == num_local_experts

        ctx.save_for_backward(re_idx_mat, re_idx_mat_w, input_epd, weights)

        output_sfd = torch.zeros(num_sfd_tokens, weights.shape[2], \
            dtype=torch.float32, device=input_epd.device)

        kernels_mm.epd_to_sfd_mm_r(output_sfd, input_epd, weights, re_idx_mat, re_idx_mat_w)

        return output_sfd.to(input_epd.dtype)

    @staticmethod
    def backward(ctx, output_sfd_grad):
        # backward and merge
        re_idx_mat, re_idx_mat_w, input_epd, weights = ctx.saved_tensors

        num_epd_tokens = input_epd.shape[0]
        num_in_features = weights.shape[1]

        input_epd_grad = torch.empty(num_epd_tokens, num_in_features, \
            dtype=output_sfd_grad.dtype, device=output_sfd_grad.device)
        weights_grad = torch.empty_like(weights)

        kernels_mm.fused_sfd_to_epd_backward_r_w(input_epd_grad, weights_grad, \
            input_epd, weights, output_sfd_grad, re_idx_mat, re_idx_mat_w)

        return input_epd_grad, weights_grad, None, None

class FusedSfd2EpdMMOp(torch.autograd.Function):

    @staticmethod
    def forward(ctx: Any, \
                input_sfd: torch.Tensor, \
                w: torch.Tensor, \
                v: torch.Tensor, \
                re_idx_mat: torch.Tensor) -> torch.Tensor:

        assert w.shape[0] == re_idx_mat.shape[1] and \
            w.shape[1] == input_sfd.shape[1] and \
            input_sfd.shape[0] == re_idx_mat.shape[0] and \
            w.shape == v.shape

        ctx.save_for_backward(re_idx_mat, input_sfd, w, v)

        num_epd_tokens = re_idx_mat.numel() - torch.sum(re_idx_mat < 0).item()

        output_epd = torch.empty(num_epd_tokens, 2 * w.shape[2], \
            dtype=input_sfd.dtype, device=input_sfd.device)

        kernels_mm.sfd_to_epd_mm_r(output_epd, input_sfd, torch.cat((w, v), dim=-1), re_idx_mat)
        
        return torch.chunk(output_epd, 2, dim=-1)

    @staticmethod
    def backward(ctx, output_epd_w_grad, output_epd_v_grad):
        # backward and merge
        re_idx_mat, input_sfd, w, v = ctx.saved_tensors

        weights = torch.cat((w, v), dim=-1)

        num_sfd_tokens = re_idx_mat.shape[0]
        num_in_features = weights.shape[1]

        input_sfd_grad = torch.zeros(num_sfd_tokens, num_in_features, \
            dtype=torch.float32, device=output_epd_w_grad.device)
        
        weights_grad = torch.empty_like(weights)

        kernels_mm.fused_epd_to_sfd_backward_r(input_sfd_grad, weights_grad, \
            input_sfd, weights, torch.cat((output_epd_w_grad, output_epd_v_grad), dim=-1), re_idx_mat)

        w_grad, v_grad = torch.chunk(weights_grad, 2, dim=-1)

        return input_sfd_grad.to(output_epd_w_grad.dtype), w_grad, v_grad, None


sfd_to_epd_mm_r = Sfd2EpdMMROp.apply
epd_to_sfd_mm_r = Epd2SfdMMROp.apply
fused_sfd_to_epd_mm_r = FusedSfd2EpdMMOp.apply
