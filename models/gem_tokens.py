"""Token selection for the G1-G5 GeM experiments.

G1: every DINOv2 patch token.
G2: DINOv2 sampled at SuperPoint keypoints.
G3: G2 tokens concatenated with SuperPoint descriptors.
G4: SuperPoint descriptors only.
G5: DINOv2 sampled at random locations, matched to the SuperPoint count.
"""
from typing import Optional, Tuple

import torch
from omegaconf import DictConfig

from models.gem_points import matched_random_points, pixel_seeds
from models.sparse_forward import _eval_seeds
from models.sparse_tokens import l2_rows, uniform_keypoints
from models.superpoint_ops import sample_dino

# Token width that reaches the linear layer in each experiment.
GEM_INPUT_DIMS = {"G1": 768, "G2": 768, "G3": 1024, "G4": 256, "G5": 768}


def needs_dino(experiment: str) -> bool:
    """Return True when the experiment reads DINOv2 features."""
    return experiment != "G4"


def needs_superpoint(experiment: str) -> bool:
    """Return True when the experiment reads SuperPoint keypoints."""
    return experiment != "G1"


def _dino_rows(rows: torch.Tensor, fusion: DictConfig) -> torch.Tensor:
    """Keep native DINOv2 magnitudes unless the recipe asks for row L2."""
    rows = rows.float()
    return l2_rows(rows) if fusion.dino_l2 else rows


def _local_rows(descriptors: torch.Tensor, fusion: DictConfig) -> torch.Tensor:
    """Return unit SuperPoint rows, scaled exactly once."""
    return l2_rows(descriptors.float()) * float(fusion.sp_scale)


def _g5_points(model, images, mask, crop_hw) -> torch.Tensor:
    """Return G5 locations: fresh in training, image-determined in evaluation."""
    border = model.superpoint.border
    if model.training:
        return matched_random_points(mask, crop_hw, border, model.point_generator)
    if model.cfg.model.get("eval_points", "pixel_hash") == "legacy_checksum":
        seeds = _eval_seeds(images)
        return uniform_keypoints(mask, crop_hw, border, seeds=seeds)
    return matched_random_points(mask, crop_hw, border, seeds=pixel_seeds(images))


def build_gem_tokens(
    model, images: torch.Tensor, patch: Optional[torch.Tensor]
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Select the tokens that the model's experiment feeds to GeM.

    Args:
        model: ``GemVPRModel`` holding the experiment, recipe and encoders.
        images: ImageNet-normalized images ``[B, 3, H, W]``.
        patch: DINOv2 patch map, or None for G4.

    Returns:
        Tokens ``[B, K, C]`` and the valid mask ``[B, K]``.
    """
    experiment, fusion = model.experiment, model.cfg.model.fusion
    if experiment not in GEM_INPUT_DIMS:
        raise ValueError(f"Unknown GeM experiment {experiment!r}")
    if experiment == "G1":
        rows = _dino_rows(patch.flatten(2).transpose(1, 2), fusion)
        return rows, rows.new_ones(rows.shape[:2], dtype=torch.bool)
    keypoints, descriptors, mask, crop_hw = model.superpoint.detect(images)
    valid = mask.unsqueeze(-1)
    if experiment == "G4":
        return _local_rows(descriptors, fusion) * valid, mask
    if experiment == "G5":
        keypoints = _g5_points(model, images, mask, crop_hw)
    height, width = images.shape[-2:]
    rows = _dino_rows(sample_dino(patch, keypoints, height, width), fusion)
    if experiment == "G3":
        rows = torch.cat([rows, _local_rows(descriptors, fusion)], dim=-1)
    return rows * valid, mask
