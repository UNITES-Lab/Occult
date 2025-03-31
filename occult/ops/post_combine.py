import torch
from typing import Any
from occult.backend import kernels_sfd


class PostCombineMergeROp(torch.autograd.Function):

    @staticmethod
    def forward(ctx: Any, \
                tokens_all_devices: torch.Tensor, \
                re_idx_mat: torch.Tensor) -> torch.Tensor:

        num_toks_orig = re_idx_mat.shape[0]
        num_features = tokens_all_devices.shape[1]

        ctx.save_for_backward(re_idx_mat)

        tokens_merged = torch.empty(num_toks_orig, num_features, \
            dtype=tokens_all_devices.dtype, device=tokens_all_devices.device)

        kernels_sfd.merge_with_sum(tokens_merged, tokens_all_devices, re_idx_mat)

        return tokens_merged

    @staticmethod
    def backward(ctx, tokens_merged_grad):
        re_idx_mat = ctx.saved_tensors[0]

        num_sfd_tokens = re_idx_mat.numel() - torch.sum(re_idx_mat < 0).item()
        num_features = tokens_merged_grad.shape[1]

        tokens_all_devices_grad = torch.empty(num_sfd_tokens, num_features, \
            dtype=tokens_merged_grad.dtype, device=tokens_merged_grad.device)

        kernels_sfd.post_combine_assign_r(tokens_all_devices_grad, tokens_merged_grad, re_idx_mat)

        return tokens_all_devices_grad, None


post_combine_merge_r = PostCombineMergeROp.apply
