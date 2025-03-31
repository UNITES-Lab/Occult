import torch
from typing import Any
from occult.backend import kernels_sfd


class PreDispatch0Op(torch.autograd.Function):

    @staticmethod
    def forward(ctx: Any, \
                top_expert: torch.Tensor, \
                global_experts: torch.Tensor, \
                num_devices: int) -> torch.Tensor:

        num_tokens = top_expert.shape[0]

        re_idx_mat = torch.empty(num_tokens, num_devices, device=top_expert.device, dtype=torch.int32)
        num_tokens_per_device = torch.zeros(num_devices, device=top_expert.device, dtype=torch.int32)

        kernels_sfd.pre_dispatch(re_idx_mat, num_tokens_per_device, top_expert, global_experts, num_devices)

        return re_idx_mat, num_tokens_per_device


class PreDispatchAssignReIdxOp(torch.autograd.Function):

    @staticmethod
    def forward(ctx: Any, \
                x: torch.Tensor, \
                te: torch.Tensor, \
                ew: torch.Tensor, \
                re_idx_mat: torch.Tensor, \
                num_sfd_toks: int) -> torch.Tensor:
        
        num_features = x.shape[1]
        top_k = te.shape[1]

        ctx.save_for_backward(re_idx_mat)

        x_sfd = torch.empty(num_sfd_toks, num_features, dtype=x.dtype, device=x.device)
        te_sfd = torch.empty(num_sfd_toks, top_k, dtype=te.dtype, device=te.device)
        ew_sfd = torch.empty(num_sfd_toks, top_k, dtype=ew.dtype, device=ew.device)

        kernels_sfd.fused_pre_dispatch_assign_r(x_sfd, te_sfd, ew_sfd, x, te, ew, re_idx_mat)

        return x_sfd, te_sfd, ew_sfd

    @staticmethod
    def backward(ctx, x_sfd_grad, te_sfd_grad, ew_sfd_grad):
        # Sum the sfd grad of x using re_idx_mat
        re_idx_mat = ctx.saved_tensors[0]

        num_orig_toks = re_idx_mat.shape[0]
        num_features = x_sfd_grad.shape[1]

        x_grad_merged = torch.empty(num_orig_toks, num_features, dtype=x_sfd_grad.dtype, device=x_sfd_grad.device)

        kernels_sfd.merge_with_sum(x_grad_merged, x_sfd_grad, re_idx_mat)

        return x_grad_merged, None, None, None, None


pre_dispatch = PreDispatch0Op.apply
pre_dispatch_assign_re_idx = PreDispatchAssignReIdxOp.apply
