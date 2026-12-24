"""SALAD Lightning module: setup and epoch hooks."""
import pytorch_lightning as pl
from omegaconf import DictConfig

import utils
from models import helper
from models.sparse_forward import dense_retrain_descriptor, sparse_descriptor
from vpr_model_build import build_backbone, build_projection, build_superpoint, freeze_module
from vpr_model_optim import OptimiserMixin
from vpr_model_train import TrainingMixin
from vpr_model_val import ValidationMixin

_ALLOWED_TYPES = ("salad_baseline", "salad_superpoint", "salad_sparse")


class VPRModel(TrainingMixin, ValidationMixin, OptimiserMixin, pl.LightningModule):
    """SALAD model driven by one OmegaConf config."""

    def __init__(self, cfg: DictConfig) -> None:
        """Build the backbone, aggregator, optional SuperPoint path, loss, and miner."""
        super().__init__()
        if cfg.model.type not in _ALLOWED_TYPES:
            raise ValueError(f"Unsupported model.type {cfg.model.type!r}")
        self.cfg = cfg
        self.faiss_gpu = cfg.training.faiss_gpu
        self.last_fallback_rate = 0.0
        self.backbone = build_backbone(cfg)
        agg_cfg = dict(cfg.model.aggregator)
        agg_cfg.setdefault("use_predictor_head", False)
        if cfg.model.type == "salad_superpoint":
            if int(agg_cfg.get("num_channels", 0)) != 1024:
                raise ValueError("salad_superpoint requires aggregator.num_channels=1024")
            agg_cfg.setdefault("token_channels", 768)
        self.aggregator = helper.get_aggregator("SALAD", agg_cfg)
        self.superpoint = build_superpoint(cfg)
        self.projection = build_projection(cfg)
        self._load_initialization(cfg)
        if cfg.model.type == "salad_sparse":
            freeze_module(self.backbone)
            freeze_module(self.superpoint)
        self.loss_fn = utils.get_loss(cfg.loss.vpr_loss)
        self.miner = utils.get_miner(cfg.loss.miner, cfg.loss.miner_margin)
        self.val_outputs = []
        self._loss_acc = utils.LossAccumulator(cfg.training.log_interval)

    def _load_initialization(self, cfg: DictConfig) -> None:
        """Copy S0 backbone and SALAD weights when ``init_from`` is set."""
        init_ckpt = cfg.model.get("init_from") or cfg.model.get("init_aggregator_from")
        if not init_ckpt:
            return
        from utils.checkpoint import load_aggregator_weights, load_prefixed_weights
        if cfg.model.type == "salad_sparse":
            load_prefixed_weights(self.backbone, init_ckpt, "backbone.")
            load_aggregator_weights(self.aggregator, init_ckpt)
        elif cfg.model.get("init_aggregator_from"):
            load_aggregator_weights(self.aggregator, cfg.model.init_aggregator_from)

    def train(self, mode: bool = True):
        """Keep frozen modules in eval mode after Lightning calls ``train()``."""
        super().train(mode)
        if self.cfg.model.type == "salad_sparse":
            freeze_module(self.backbone)
            freeze_module(self.superpoint)
        return self

    def forward(self, x):
        """Return the global SALAD descriptor for a batch of images."""
        if self.cfg.model.type == "salad_baseline":
            return self.aggregator(self.backbone(x))
        if self.cfg.model.type == "salad_superpoint":
            patch_feats, cls_token = self.backbone(x)
            tokens, mask = self._legacy_superpoint_tokens(x, patch_feats)
            return self.aggregator.forward_sparse(tokens, mask, cls_token)
        experiment = str(self.cfg.model.get("experiment", "S4")).upper()
        if experiment == "S1":
            return dense_retrain_descriptor(self, x)
        return sparse_descriptor(self, x)

    def _legacy_superpoint_tokens(self, images, patch_feats):
        """Keep the uncommitted naive SuperPoint path loadable."""
        from models.sparse_tokens import supplement_to_min_tokens
        from models.superpoint_ops import sample_dino
        keypoints, descriptors, mask, _ = self.superpoint.detect(images)
        dino = sample_dino(patch_feats, keypoints, images.shape[-2], images.shape[-1])
        scale = float((self.cfg.model.get("superpoint") or {}).get("desc_scale", 16.0))
        tokens = torch_cat_legacy(dino, descriptors * scale, mask)
        tokens, mask, _ = supplement_to_min_tokens(
            tokens, mask, patch_feats, (images.shape[-2], images.shape[-1]),
            min_tokens=int(self.aggregator.num_clusters) + 1,
            keypoints=keypoints,
        )
        return tokens, mask

    def on_fit_start(self) -> None:
        """Bind W&B metric x-axes once the run is initialized."""
        import wandb
        wandb.define_metric("trainer/global_step")
        wandb.define_metric("train/*", step_metric="trainer/global_step")
        wandb.define_metric("train_epoch/*", step_metric="epoch")

    def on_train_epoch_end(self) -> None:
        """Log epoch-level loss averages."""
        avgs = self._loss_acc.epoch_averages()
        logs = {
            "train_epoch/ms_loss": avgs["ms"],
            "train_epoch/total_loss": avgs["total"],
            "train_epoch/hard_pairs_avg": avgs["hard_pairs_avg"],
        }
        sched = self.lr_schedulers()
        if sched is not None:
            logs["train_epoch/learning_rate"] = sched.get_last_lr()[0]
        for key, value in logs.items():
            self.log(key, value, on_step=False, on_epoch=True)
        self._loss_acc.reset_epoch()


def torch_cat_legacy(dino, descriptors, mask):
    """Concatenate naive fused tokens and zero invalid rows."""
    import torch
    tokens = torch.cat([dino, descriptors], dim=-1)
    return tokens * mask.unsqueeze(-1).to(tokens.dtype)
