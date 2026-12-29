"""Frozen official SALAD DINOv2 features pooled by GeM. Nothing is trained."""
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.aggregators.gem import MaskedGeM
from models.frozen_official_rows import select_gem_rows
from models.frozen_official_runs import GEM_TRIALS, Run
from models.superpoint import SuperPointFrontend

GEM_P = 3.0


class OfficialGeM(nn.Module):
    """GeM over official SALAD DINOv2 rows, optionally with CLS after pooling."""

    def __init__(
        self,
        run: Run,
        dino: nn.Module,
        superpoint: Optional[SuperPointFrontend],
    ) -> None:
        """Store the run and shared frozen encoders.

        Args:
            run: GeM run. ``use_cls`` concatenates CLS after pooling.
            dino: Frozen official SALAD DINOv2.
            superpoint: Frozen detector, unused by T1.
        """
        super().__init__()
        if run.family != "gem" or run.trial not in GEM_TRIALS:
            raise ValueError(f"OfficialGeM cannot run {run.name}")
        self.run = run
        self.dino = dino
        self.superpoint = None if run.trial == "T1" else superpoint
        self.gem = MaskedGeM(p_init=GEM_P)
        self.requires_grad_(False)
        self.eval()

    def train(self, mode: bool = True) -> "OfficialGeM":
        """Keep the frozen trial in eval mode."""
        return super().train(False)

    @torch.no_grad()
    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Return a unit descriptor for each image.

        Args:
            images: Input batch ``[B, 3, H, W]``.

        Returns:
            L2-normalized descriptors. CLS-on widths are 1536 or 1792.
        """
        patch, cls = self.dino(images)
        rows, mask = select_gem_rows(
            self.run.trial, self.run.cap, images, patch, self.superpoint
        )
        pooled = self.gem(rows, mask)
        if self.run.use_cls:
            pooled = torch.cat([pooled, cls.float()], dim=-1)
        return F.normalize(pooled, p=2, dim=-1)
