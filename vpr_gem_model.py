"""GeM Lightning module for the G1-G5 token experiments."""
import pytorch_lightning as pl
import torch
import torch.nn.functional as F
from omegaconf import DictConfig

import utils
from models.aggregators.gem import MaskedGeM
from models.gem_recipe import recipe_name
from models.gem_stats import gradient_stats, token_stats
from models.gem_tokens import GEM_INPUT_DIMS, build_gem_tokens, needs_dino, needs_superpoint
from models.projection import TokenProjection
from models.superpoint import SuperPointFrontend
from vpr_model_build import build_backbone
from vpr_model_logging import EpochLoggingMixin
from vpr_model_optim import OptimiserMixin
from vpr_model_train import TrainingMixin
from vpr_model_val import ValidationMixin


class GemVPRModel(
    TrainingMixin, ValidationMixin, OptimiserMixin, EpochLoggingMixin, pl.LightningModule,
):
    """Selected tokens, one linear layer, masked GeM, then L2 normalization."""

    def __init__(self, cfg: DictConfig) -> None:
        """Build only the branches that the experiment needs."""
        super().__init__()
        self.experiment = str(cfg.model.experiment).upper()
        if self.experiment not in GEM_INPUT_DIMS:
            raise ValueError(f"Unknown GeM experiment {self.experiment!r}")
        self.recipe = recipe_name(cfg.model)
        self.cfg = cfg
        self.faiss_gpu = cfg.training.faiss_gpu
        self.last_fallback_rate = None  # GeM never pads short images.
        self.point_generator = torch.Generator().manual_seed(int(cfg.training.get("seed") or 0))
        self.token_stats = {}
        self.backbone = build_backbone(cfg) if needs_dino(self.experiment) else None
        self.superpoint = None
        if needs_superpoint(self.experiment):
            self.superpoint = SuperPointFrontend(**dict(cfg.model.superpoint))
        self.projection = TokenProjection(
            GEM_INPUT_DIMS[self.experiment], int(cfg.model.projection.out_dim)
        )
        # The default bias is as large as unit-length rows and would make all
        # descriptors start out nearly identical.
        torch.nn.init.zeros_(self.projection.linear.bias)
        self.gem = MaskedGeM(**dict(cfg.model.gem))
        self.loss_fn = utils.get_loss(cfg.loss.vpr_loss)
        self.miner = utils.get_miner(cfg.loss.miner, cfg.loss.miner_margin)
        self.val_outputs = []
        self._loss_acc = utils.LossAccumulator(cfg.training.log_interval)

    def train(self, mode: bool = True):
        """Keep frozen encoders in eval mode after Lightning calls ``train()``."""
        super().train(mode)
        if self.superpoint is not None:
            self.superpoint.eval()
        if self.backbone is not None and self.recipe != "ft4unit":
            self.backbone.eval()
        return self

    def on_fit_start(self) -> None:
        """Reseed after model construction so every variant sees the same images."""
        super().on_fit_start()
        seed = self.cfg.training.get("seed")
        if seed is not None:
            torch.manual_seed(int(seed))
            self.point_generator = torch.Generator().manual_seed(int(seed))

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Return unit-norm descriptors ``[B, out_dim]`` for a batch of images."""
        patch = None
        if self.backbone is not None:
            features = self.backbone(images)
            # The CLS token is dropped: only selected tokens may reach GeM.
            patch = features[0] if isinstance(features, tuple) else features
        tokens, mask = build_gem_tokens(self, images, patch)
        projected = self.projection(tokens)
        descriptors = F.normalize(self.gem(projected, mask), p=2, dim=-1)
        if self.training:
            cap = None if self.superpoint is None else self.superpoint.max_keypoints
            self.token_stats = token_stats(
                self.experiment, tokens.detach(), mask, projected.detach(),
                descriptors.detach(), images, cap,
            )
            self.token_stats["train/gem_p"] = self.gem.p.detach().clone()
        return descriptors

    def on_before_optimizer_step(self, optimizer) -> None:
        """Log the shared gradient norm plus the GeM gradient diagnostics."""
        super().on_before_optimizer_step(optimizer)
        self.log_dict(gradient_stats(self), on_step=True, on_epoch=False, logger=True)

    def training_step(self, batch, batch_idx):
        """Run the shared training step, then log the token statistics."""
        output = super().training_step(batch, batch_idx)
        self.log_dict(self.token_stats, on_step=True, on_epoch=False, logger=True)
        return output
