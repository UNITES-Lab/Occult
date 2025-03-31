import torch
from typing import Any, Tuple
from occult.backend import kernels_sfd


class PostDispatch0Op(torch.autograd.Function):

    @staticmethod
    def forward(ctx: Any, \
                summed_te_sfd_r: torch.Tensor, \
                summed_ew_sfd_r: torch.Tensor, \
                local_experts: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:

        num_local_experts = local_experts.shape[0]
        num_sfd_tokens = summed_te_sfd_r.shape[0]

        re_idx_mat = torch.ones(num_sfd_tokens, num_local_experts, device=summed_ew_sfd_r.device, dtype=torch.int32)
        re_idx_mat_w = torch.ones(num_sfd_tokens, num_local_experts, device=summed_ew_sfd_r.device, dtype=summed_ew_sfd_r.dtype)
        num_tokens_per_expert = torch.zeros(num_local_experts, device=summed_ew_sfd_r.device, dtype=torch.int32)

        kernels_sfd.post_dispatch(re_idx_mat, re_idx_mat_w, num_tokens_per_expert, summed_te_sfd_r, summed_ew_sfd_r, local_experts)

        return re_idx_mat, re_idx_mat_w


post_dispatch = PostDispatch0Op.apply
