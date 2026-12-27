"""Token selection for the G1-G5 GeM experiments.

G1: every DINOv2 patch token.
G2: DINOv2 sampled at SuperPoint keypoints.
G3: G2 tokens concatenated with SuperPoint descriptors.
G4: SuperPoint descriptors only.
G5: DINOv2 sampled at uniform locations, matched to the SuperPoint count.
"""
from typing import Optional, Tuple

import torch

from models.sparse_forward import _eval_seeds
from models.sparse_tokens import fuse_context_and_local, l2_rows, uniform_keypoints
from models.superpoint_ops import sample_dino

# Token width that reaches the linear layer in each experiment.
GEM_INPUT_DIMS = {"G1": 768, "G2": 768, "G3": 1024, "G4": 256, "G5": 768}


def needs_dino(experiment: str) -> bool:
    """Return True when the experiment reads DINOv2 features."""
    return experiment != "G4"


def needs_superpoint(experiment: str) -> bool:
    """Return True when the experiment reads SuperPoint keypoints."""
    return experiment != "G1"


def dense_tokens(patch: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Flatten a patch map ``[B, C, H, W]`` to L2-normalized rows and a full mask."""
    tokens = l2_rows(patch.float().flatten(2).transpose(1, 2))
    return tokens, tokens.new_ones(tokens.shape[:2], dtype=torch.bool)


def build_gem_tokens(
    experiment: str,
    images: torch.Tensor,
    patch: Optional[torch.Tensor],
    superpoint: Optional[torch.nn.Module],
    training: bool,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Select the tokens that one experiment feeds to GeM.

    Args:
        experiment: ``G1`` to ``G5``.
        images: ImageNet-normalized images ``[B, 3, H, W]``.
        patch: DINOv2 patch map, or None for G4.
        superpoint: Frozen SuperPoint frontend, or None for G1.
        training: If True, G5 redraws locations at random on every call.
            Otherwise its locations depend only on the image content.

    Returns:
        Tokens ``[B, K, C]`` and the valid mask ``[B, K]``.

    Raises:
        ValueError: If ``experiment`` is unknown.
    """
    if experiment not in GEM_INPUT_DIMS:
        raise ValueError(f"Unknown GeM experiment {experiment!r}")
    if experiment == "G1":
        return dense_tokens(patch)
    keypoints, descriptors, mask, crop_hw = superpoint.detect(images)
    valid = mask.unsqueeze(-1)
    if experiment == "G4":
        return l2_rows(descriptors.float()) * valid, mask
    if experiment == "G5":
        seeds = None if training else _eval_seeds(images)
        keypoints = uniform_keypoints(mask, crop_hw, superpoint.border, seeds=seeds)
    height, width = images.shape[-2:]
    context = sample_dino(patch, keypoints, height, width, pixel_centers=True)
    if experiment == "G3":
        fused = fuse_context_and_local(context, descriptors.float(), mask, False)
        return fused, mask
    return l2_rows(context) * valid, mask
