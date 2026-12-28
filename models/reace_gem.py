"""ReACE-style features pooled by a fixed GeM layer. Nothing is trained.

T1: every DINOv2 patch (baseline).
T2: DINOv2 sampled at SuperPoint keypoints.
T3: T2 rows concatenated with SuperPoint descriptors x16.
T4: DINOv2 sampled at random locations, with the same count as T2.
"""
from typing import NamedTuple, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.aggregators.gem import MaskedGeM
from models.backbones.dinov2 import FrozenDINOv2
from models.gem_points import matched_random_points, pixel_seeds
from models.superpoint import SuperPointFrontend
from models.superpoint_ops import sample_dino

BACKBONE = "dinov2_vitb14"
GEM_P = 3.0
SP_SCALE = 16.0  # ReACE's desc_scale, sqrt(256).
CAPS = (256, 512, 1536)
SUPERPOINT = {
    "max_keypoints": max(CAPS), "nms_radius": 4, "score_threshold": 0.005, "border": 4,
}


class Run(NamedTuple):
    """One evaluated setup. ``cap`` is None for the dense baseline."""

    trial: str
    cap: Optional[int] = None

    @property
    def name(self) -> str:
        """Return a label such as ``T2_k256``, used for cache folders."""
        return self.trial if self.cap is None else f"{self.trial}_k{self.cap}"


RUNS = (
    Run("T1"),
    *(Run("T2", cap) for cap in CAPS),
    Run("T3", max(CAPS)),
    *(Run("T4", cap) for cap in CAPS),
)


def build_encoders() -> Tuple[FrozenDINOv2, SuperPointFrontend]:
    """Load the frozen DINOv2 and SuperPoint networks that every run shares."""
    return FrozenDINOv2(BACKBONE), SuperPointFrontend(**SUPERPOINT)


class ReaceGeM(nn.Module):
    """Frozen features, GeM with fixed p, then one L2 step per image."""

    def __init__(
        self, run: Run, dino: nn.Module, superpoint: Optional[SuperPointFrontend]
    ) -> None:
        """Store the run and the shared encoders. T1 ignores ``superpoint``."""
        super().__init__()
        if run not in RUNS:
            raise ValueError(f"Unknown run {run}. Options: {[r.name for r in RUNS]}")
        self.run = run
        self.dino = dino
        self.superpoint = None if run.trial == "T1" else superpoint
        self.gem = MaskedGeM(p_init=GEM_P)
        self.requires_grad_(False)
        self.eval()

    def select_rows(
        self, images: torch.Tensor, patch: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return rows ``[B, N, C]`` and the valid mask ``[B, N]`` for GeM."""
        if self.run.trial == "T1":
            rows = patch.float().flatten(2).transpose(1, 2)
            return rows, rows.new_ones(rows.shape[:2], dtype=torch.bool)
        points, descriptors, mask, crop_hw = self.superpoint.detect(images)
        if self.run.trial == "T4":
            points = matched_random_points(
                mask, crop_hw, self.superpoint.border, seeds=pixel_seeds(images)
            )
        # Slots are sorted by score, so a prefix is the top-K selection. Random
        # points are cut the same way, which keeps smaller caps nested in larger ones.
        cap = self.run.cap
        points, descriptors, mask = points[:, :cap], descriptors[:, :cap], mask[:, :cap]
        rows = sample_dino(patch, points, *images.shape[-2:])
        if self.run.trial == "T3":
            rows = torch.cat([rows, descriptors.float() * SP_SCALE], dim=-1)
        return rows * mask.unsqueeze(-1), mask

    @torch.no_grad()
    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Return unit descriptors ``[B, 768]``, or ``[B, 1024]`` for T3."""
        patch, _ = self.dino(images)  # The CLS token is dropped.
        rows, mask = self.select_rows(images, patch)
        return F.normalize(self.gem(rows, mask), p=2, dim=-1)
