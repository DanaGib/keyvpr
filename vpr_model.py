"""SALAD Lightning module: setup and epoch hooks."""
import pytorch_lightning as pl
from omegaconf import DictConfig

import utils
from models import helper
from vpr_model_optim import OptimiserMixin
from vpr_model_train import TrainingMixin
from vpr_model_val import ValidationMixin


class VPRModel(TrainingMixin, ValidationMixin, OptimiserMixin, pl.LightningModule):
    """SALAD model driven by one OmegaConf config."""

    def __init__(self, cfg: DictConfig) -> None:
        """Build the backbone, aggregator, loss, and miner.

        Args:
            cfg: Training config. ``model.type`` must be ``salad_baseline``.

        Raises:
            ValueError: If the config selects another model type.
        """
        super().__init__()
        if cfg.model.type != "salad_baseline":
            raise ValueError(f"KeyVPR trains salad_baseline only, got {cfg.model.type!r}")
        self.cfg = cfg
        self.faiss_gpu = cfg.training.faiss_gpu
        bb = cfg.model.backbone
        self.backbone = helper.get_backbone(bb.arch, {
            "num_trainable_blocks": bb.num_trainable_blocks,
            "return_token": bb.return_token,
            "norm_layer": bb.norm_layer,
        })
        self.aggregator = helper.get_aggregator("SALAD", dict(cfg.model.aggregator))
        init_ckpt = getattr(cfg.model, "init_aggregator_from", None)
        if init_ckpt:
            from utils.checkpoint import load_aggregator_weights
            load_aggregator_weights(self.aggregator, init_ckpt)
        self.loss_fn = utils.get_loss(cfg.loss.vpr_loss)
        self.miner = utils.get_miner(cfg.loss.miner, cfg.loss.miner_margin)
        self.val_outputs = []
        self._loss_acc = utils.LossAccumulator(cfg.training.log_interval)

    def forward(self, x):
        """Return the global SALAD descriptor for a batch of images."""
        return self.aggregator(self.backbone(x))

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
