"""Select dense or SuperPoint-sampled rows for the official SALAD trials."""
from typing import Optional, Tuple

import torch

from models.superpoint import SuperPointFrontend
from models.superpoint_ops import sample_dino

SP_SCALE = 16.0


def dense_rows(patch: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return every patch token and an all-valid mask.

    Args:
        patch: DINOv2 map ``[B, C, Hf, Wf]``.

    Returns:
        Rows ``[B, N, C]`` and mask ``[B, N]``.
    """
    rows = patch.float().flatten(2).transpose(1, 2)
    return rows, rows.new_ones(rows.shape[:2], dtype=torch.bool)


def sampled_rows(
    images: torch.Tensor,
    patch: torch.Tensor,
    superpoint: SuperPointFrontend,
    cap: int,
    concat_superpoint: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample DINOv2 at the top SuperPoint keypoints.

    Args:
        images: Input batch ``[B, 3, H, W]``.
        patch: DINOv2 map ``[B, C, Hf, Wf]``.
        superpoint: Frozen detector.
        cap: Maximum keypoints kept after score sorting.
        concat_superpoint: If True, append SuperPoint descriptors times 16.

    Returns:
        Rows, valid mask, and the capped keypoints.
    """
    points, descriptors, mask, _ = superpoint.detect(images)
    points, descriptors, mask = points[:, :cap], descriptors[:, :cap], mask[:, :cap]
    rows = sample_dino(patch, points, *images.shape[-2:])
    if concat_superpoint:
        rows = torch.cat([rows, descriptors.float() * SP_SCALE], dim=-1)
    return rows * mask.unsqueeze(-1), mask, points


def select_gem_rows(
    trial: str,
    cap: Optional[int],
    images: torch.Tensor,
    patch: torch.Tensor,
    superpoint: Optional[SuperPointFrontend],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return GeM rows for T1, T2, or T3.

    Args:
        trial: ``T1``, ``T2``, or ``T3``.
        cap: Keypoint cap for T2 and T3.
        images: Input batch.
        patch: DINOv2 map.
        superpoint: Detector, required unless ``trial`` is T1.

    Returns:
        Rows and valid mask.
    """
    if trial == "T1":
        return dense_rows(patch)
    if superpoint is None or cap is None:
        raise ValueError(f"{trial} needs SuperPoint and a keypoint cap")
    rows, mask, _ = sampled_rows(
        images, patch, superpoint, cap, concat_superpoint=(trial == "T3")
    )
    return rows, mask
