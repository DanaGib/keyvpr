"""SuperPoint NMS and bilinear sampling helpers."""
from typing import Tuple

import torch
import torch.nn.functional as F


def simple_nms(scores: torch.Tensor, radius: int) -> torch.Tensor:
    """Keep local score maxima inside a square of side ``2 * radius + 1``.

    Args:
        scores: Dense score map ``[B, H, W]``.
        radius: Suppression radius in pixels.

    Returns:
        Score map with non-maxima zeroed.
    """
    def max_pool(x: torch.Tensor) -> torch.Tensor:
        return F.max_pool2d(x, kernel_size=radius * 2 + 1, stride=1, padding=radius)

    zeros = torch.zeros_like(scores)
    max_mask = scores == max_pool(scores)
    for _ in range(2):
        supp_mask = max_pool(max_mask.float()) > 0
        supp_scores = torch.where(supp_mask, zeros, scores)
        new_max = supp_scores == max_pool(supp_scores)
        max_mask = max_mask | (new_max & ~supp_mask)
    return torch.where(max_mask, scores, zeros)


def sample_descriptors(
    keypoints: torch.Tensor, descriptors: torch.Tensor, stride: int = 8
) -> torch.Tensor:
    """Bilinearly sample the coarse descriptor map at integer ``(x, y)``.

    Args:
        keypoints: Integer pixel indices ``[B, K, 2]``.
        descriptors: Coarse map ``[B, C, H/stride, W/stride]``.
        stride: SuperPoint descriptor stride.

    Returns:
        L2-normalized descriptors ``[B, K, C]``.
    """
    b, c, h, w = descriptors.shape
    pts = keypoints - stride / 2 + 0.5
    scale = pts.new_tensor(
        [w * stride - stride / 2 - 0.5, h * stride - stride / 2 - 0.5]
    )
    pts = (pts / scale) * 2 - 1
    sampled = F.grid_sample(
        descriptors,
        pts.view(b, 1, -1, 2),
        mode="bilinear",
        align_corners=True,
        padding_mode="border",
    )
    return F.normalize(sampled.reshape(b, c, -1), p=2, dim=1).transpose(1, 2)


def sample_dino(
    patch_feats: torch.Tensor,
    keypoints: torch.Tensor,
    height: int,
    width: int,
    pixel_centers: bool = True,
) -> torch.Tensor:
    """Bilinearly sample the DINOv2 patch map.

    Args:
        patch_feats: Patch tokens ``[B, C, Hf, Wf]``.
        keypoints: ``(x, y)`` coordinates ``[B, K, 2]``.
        height: Image height that produced ``patch_feats``.
        width: Image width that produced ``patch_feats``.
        pixel_centers: If True, ``keypoints`` are integer pixel indices and
            sampling uses the pixel-center convention ``index + 0.5``.

    Returns:
        Sampled features ``[B, K, C]``.
    """
    xy = keypoints + 0.5 if pixel_centers else keypoints
    grid = torch.stack(
        [2 * xy[..., 0] / width - 1, 2 * xy[..., 1] / height - 1], dim=-1
    )
    sampled = F.grid_sample(
        patch_feats.float(),
        grid.unsqueeze(2),
        mode="bilinear",
        align_corners=False,
        padding_mode="border",
    )
    return sampled.squeeze(-1).transpose(1, 2)


def pixel_index_to_patch_coord(index: float, patch: int = 14) -> float:
    """Map a zero-based pixel index to the DINOv2 patch-center coordinate.

    Args:
        index: Integer pixel index.
        patch: Patch size in pixels.

    Returns:
        Continuous patch-grid coordinate.
    """
    return (index + 0.5) / patch - 0.5
