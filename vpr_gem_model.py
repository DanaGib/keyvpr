"""GeM Lightning module for the G1-G5 token experiments."""
import pytorch_lightning as pl
import torch
import torch.nn.functional as F
from omegaconf import DictConfig

import utils
from models.aggregators.gem import MaskedGeM
from models.gem_tokens import (
    GEM_INPUT_DIMS, build_gem_tokens, needs_dino, needs_superpoint,
)
from models.projection import TokenProjection
from models.superpoint import SuperPointFrontend
from vpr_model_build import build_backbone
from vpr_model_logging import EpochLoggingMixin
from vpr_model_optim import OptimiserMixin
from vpr_model_train import TrainingMixin
from vpr_model_val import ValidationMixin


class GemVPRModel(
    TrainingMixin, ValidationMixin, OptimiserMixin, EpochLoggingMixin,
    pl.LightningModule,
):
    """Selected tokens, one linear layer, masked GeM, then L2 normalization."""

    def __init__(self, cfg: DictConfig) -> None:
        """Build only the branches that ``cfg.model.experiment`` needs.

        Raises:
            ValueError: If the experiment is not one of G1 to G5.
        """
        super().__init__()
        self.experiment = str(cfg.model.experiment).upper()
        if self.experiment not in GEM_INPUT_DIMS:
            raise ValueError(f"Unknown GeM experiment {self.experiment!r}")
        self.cfg = cfg
        self.faiss_gpu = cfg.training.faiss_gpu
        self.last_fallback_rate = None  # GeM never pads short images.
        self.token_stats = {}
        self.backbone = build_backbone(cfg) if needs_dino(self.experiment) else None
        self.superpoint = None
        if needs_superpoint(self.experiment):
            self.superpoint = SuperPointFrontend(**dict(cfg.model.superpoint))
        out_dim = int(cfg.model.projection.out_dim)
        self.projection = TokenProjection(GEM_INPUT_DIMS[self.experiment], out_dim)
        # The default bias is as large as the projected unit-norm tokens. It
        # would make all descriptors start out nearly identical.
        torch.nn.init.zeros_(self.projection.linear.bias)
        self.gem = MaskedGeM(**dict(cfg.model.gem))
        self.loss_fn = utils.get_loss(cfg.loss.vpr_loss)
        self.miner = utils.get_miner(cfg.loss.miner, cfg.loss.miner_margin)
        self.val_outputs = []
        self._loss_acc = utils.LossAccumulator(cfg.training.log_interval)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Return unit-norm descriptors ``[B, out_dim]`` for a batch of images."""
        patch = None
        if self.backbone is not None:
            features = self.backbone(images)
            # The CLS token is dropped: only selected tokens may reach GeM.
            patch = features[0] if isinstance(features, tuple) else features
        tokens, mask = build_gem_tokens(
            self.experiment, images, patch, self.superpoint, self.training
        )
        projected = self.projection(tokens)
        if self.training:
            self.token_stats = self._collect_stats(projected.detach(), mask)
        return F.normalize(self.gem(projected, mask), p=2, dim=-1)

    def _collect_stats(self, projected: torch.Tensor, mask: torch.Tensor) -> dict:
        """Summarize token counts and activations to detect a GeM collapse."""
        counts = mask.sum(dim=1).float()
        positive = (projected > 0).float().mean(dim=-1)
        return {
            "train/valid_tokens": counts.mean(),
            "train/empty_images": (counts == 0).float().mean(),
            "train/positive_frac": (positive * mask).sum() / counts.sum().clamp_min(1),
            "train/gem_p": self.gem.p.detach().clone(),
        }

    def training_step(self, batch, batch_idx):
        """Run the shared training step, then log the token statistics."""
        output = super().training_step(batch, batch_idx)
        self.log_dict(self.token_stats, on_step=True, on_epoch=False, logger=True)
        return output
