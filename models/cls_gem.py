"""Frozen zero-shot descriptors for the P1 CLS contribution study.

P1.1 uses the L2-normalized CLS token alone. P1.2 appends CLS to the sampled
tokens before GeM, where its nominal share is ``1 / (n + 1)`` for ``n`` valid
keypoints and its negative values are clamped. See ``models.cls_gem_tokens``.
"""
from typing import List, Optional, Tuple

import torch
import torch.nn as nn

from models.aggregators.gem import MaskedGeM
from models.cls_gem_runs import RUNS, Run
from models.cls_gem_tokens import pool_descriptor, unit
from models.frozen_official_rows import select_gem_rows
from models.reace_gem import GEM_P


class CountingDetector:
    """Wrap a SuperPoint detector and keep the keypoint counts it finds."""

    def __init__(self, detector: nn.Module) -> None:
        """Store the shared detector."""
        self.detector = detector
        self.counts: List[torch.Tensor] = []

    def detect(self, images: torch.Tensor) -> Tuple:
        """Detect keypoints and record each image's count before any cap."""
        output = self.detector.detect(images)
        self.counts.append(output[2].sum(dim=1).cpu())
        return output


class ClsGeM(nn.Module):
    """Frozen DINOv2 features combined with CLS as ``run.mode`` specifies."""

    def __init__(
        self, run: Run, dino: nn.Module, superpoint: Optional[nn.Module]
    ) -> None:
        """Store the run and the shared encoders.

        Args:
            run: One entry of ``RUNS``.
            dino: Frozen backbone returning ``(patches, cls)``.
            superpoint: Frozen detector, required by sampled runs.
        """
        super().__init__()
        if run not in RUNS:
            raise ValueError(f"Unknown run {run}")
        if run.sampled and superpoint is None:
            raise ValueError(f"{run.name} needs SuperPoint")
        self.run = run
        self.dino = dino
        self.superpoint = superpoint if run.sampled else None
        self.counter = CountingDetector(superpoint) if run.sampled else None
        self.gem = None if run.mode == "only" else MaskedGeM(p_init=GEM_P)
        self.requires_grad_(False)
        self.eval()

    def train(self, mode: bool = True) -> "ClsGeM":
        """Keep every component in eval mode."""
        return super().train(False)

    def pop_counts(self) -> torch.Tensor:
        """Return and clear the uncapped counts recorded since the last call."""
        if self.counter is None or not self.counter.counts:
            return torch.zeros(0, dtype=torch.long)
        counts = torch.cat(self.counter.counts)
        self.counter.counts = []
        return counts

    @torch.no_grad()
    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Return unit descriptors ``[B, run.dim]`` for images ``[B, 3, H, W]``."""
        patch, cls = self.dino(images)
        if self.run.mode == "only":
            return unit(cls)
        trial = "T2" if self.run.sampled else "T1"
        rows, mask = select_gem_rows(trial, self.run.cap, images, patch, self.counter)
        return pool_descriptor(self.run.mode, self.gem, rows, mask, cls)
