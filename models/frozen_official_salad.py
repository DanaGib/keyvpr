"""Frozen official SALAD head on dense or SuperPoint-sampled DINOv2 rows."""
from typing import Optional

import torch
import torch.nn as nn

from models.aggregators.salad import SALAD
from models.frozen_official_rows import dense_rows, sampled_rows
from models.frozen_official_runs import SALAD_TRIALS, Run
from models.salad_fill import MIN_SALAD_TOKENS, fill_native_tokens
from models.superpoint import SuperPointFrontend


class OfficialSalad(nn.Module):
    """Official SALAD aggregation for salad_T1 and salad_T2."""

    def __init__(
        self,
        run: Run,
        dino: nn.Module,
        head: SALAD,
        superpoint: Optional[SuperPointFrontend],
    ) -> None:
        """Store the run, frozen backbone, frozen head, and optional detector."""
        super().__init__()
        if run.family != "salad" or run.trial not in SALAD_TRIALS:
            raise ValueError(f"OfficialSalad cannot run {run.name}")
        self.run = run
        self.dino = dino
        self.head = head
        self.superpoint = None if run.trial == "salad_T1" else superpoint
        self.filled_images = 0
        self.seen_images = 0
        self.requires_grad_(False)
        self.eval()

    def train(self, mode: bool = True) -> "OfficialSalad":
        """Keep the frozen trial in eval mode."""
        return super().train(False)

    def reset_fill_stats(self) -> None:
        """Clear the Sinkhorn fill counters before a dataset."""
        self.filled_images = 0
        self.seen_images = 0

    @property
    def fill_rate(self) -> Optional[float]:
        """Return the fraction of images that needed dense fill tokens."""
        if self.run.trial != "salad_T2" or self.seen_images == 0:
            return None
        return self.filled_images / self.seen_images

    @torch.no_grad()
    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Return the 8448-d official SALAD descriptor."""
        patch, cls = self.dino(images)
        if self.run.trial == "salad_T1":
            return self.head((patch, cls))
        rows, mask, points = sampled_rows(
            images, patch, self.superpoint, self.run.cap, concat_superpoint=False
        )
        min_tokens = int(self.head.num_clusters) + 1
        rows, mask, fallback = fill_native_tokens(
            rows, mask, patch, images.shape[-2:], points, min_tokens or MIN_SALAD_TOKENS
        )
        self.filled_images += int(fallback.sum().item())
        self.seen_images += int(images.shape[0])
        return self.head.forward_sparse(rows, mask, cls)
