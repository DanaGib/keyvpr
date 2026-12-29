"""Fill short SuperPoint sets with native DINOv2 patch-center rows."""
from typing import Tuple

import torch

from models.sparse_tokens import patch_center_xy, unused_patch_centers
from models.superpoint_ops import sample_dino

MIN_SALAD_TOKENS = 65


def fill_native_tokens(
    tokens: torch.Tensor,
    mask: torch.Tensor,
    patch: torch.Tensor,
    image_hw: Tuple[int, int],
    keypoints: torch.Tensor,
    min_tokens: int = MIN_SALAD_TOKENS,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pad short images with unused native patch-center DINOv2 rows.

    Args:
        tokens: Sampled rows ``[B, K, 768]``.
        mask: Valid mask ``[B, K]``.
        patch: DINOv2 map ``[B, 768, Hf, Wf]``.
        image_hw: ``(H, W)`` of the input.
        keypoints: Capped keypoints ``[B, K, 2]``.
        min_tokens: Sinkhorn minimum, clusters plus one.

    Returns:
        Tokens, mask, and a per-image flag that fill was required.
    """
    batch, slots, dim = tokens.shape
    height, width = image_hw
    need = max(slots, min_tokens)
    if need > slots:
        tokens = torch.cat([tokens, tokens.new_zeros(batch, need - slots, dim)], dim=1)
        mask = torch.cat([mask, mask.new_zeros(batch, need - slots)], dim=1)
    fallback = mask.sum(dim=-1) < min_tokens
    if not bool(fallback.any()):
        return tokens, mask, fallback
    tokens, mask = tokens.clone(), mask.clone()
    centers = patch_center_xy(height, width, tokens.device, tokens.dtype)
    for index in range(batch):
        valid_n = int(mask[index].sum().item())
        if valid_n >= min_tokens:
            continue
        take = min_tokens - valid_n
        pool = unused_patch_centers(
            keypoints[index], mask[index, : keypoints.shape[1]], height, width
        )
        if pool.shape[0] == 0:
            pool = centers
        chosen = pool[:take]
        if chosen.shape[0] < take:
            reps = (take + chosen.shape[0] - 1) // chosen.shape[0]
            chosen = chosen.repeat(reps, 1)[:take]
        sampled = sample_dino(
            patch[index : index + 1], chosen.unsqueeze(0), height, width, False
        )[0]
        free = (~mask[index]).nonzero(as_tuple=False).squeeze(1)
        tokens[index, free[:take]] = sampled
        mask[index, free[:take]] = True
    return tokens, mask, fallback
