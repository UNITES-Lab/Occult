from typing import Any, Tuple

import torch

# Wrap this in a try-block with better error message and
# instructions for building the c++ operations.
try:
    import occult_ops as ops  # type: ignore
except ModuleNotFoundError as e:
    raise ModuleNotFoundError("No module named 'occult_ops'.") from e


class BrimCondense(torch.autograd.Function):

    @staticmethod
    def forward(ctx: Any, \
                brim: torch.Tensor,
                brim_w: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:

        num_tokens_per_exp = torch.sum(torch.ge(brim, 0), dim=0, keepdim=False)
        exp_bounds = torch.ceil(torch.div(num_tokens_per_exp, 128)).cumsum(dim=0).to(torch.int32)

        num_sfd_tokens, num_exps = brim.shape[0], brim.shape[1]
        num_tiles = exp_bounds[-1].item()

        exps_list = torch.zeros(num_tiles, dtype=torch.int16, device=brim.device)
        tiles_sfd = - torch.ones(num_tiles, 128, dtype=torch.int32, device=brim.device)
        tiles_epd = - torch.ones(num_tiles, 128, dtype=torch.int32, device=brim.device)
        tiles_w = torch.zeros(num_tiles, 128, dtype=brim_w.dtype, device=brim_w.device)

        ops.brim_condense(
            exps_list, tiles_sfd, tiles_epd, tiles_w,
            brim, brim_w, exp_bounds
        )

        return exps_list, tiles_sfd, tiles_epd, tiles_w, exp_bounds


brim_condense = BrimCondense.apply
