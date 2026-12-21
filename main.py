"""Train SALAD on GSV-Cities.

    python main.py
    python main.py wandb.run_name=baseline_v1 training.lr=6e-5
"""
import argparse
from datetime import datetime

import pytorch_lightning as pl
from omegaconf import OmegaConf
from pytorch_lightning.callbacks import EarlyStopping
from pytorch_lightning.loggers import WandbLogger

from dataloaders.GSVCitiesDataloader import GSVCitiesDataModule
from utils.model_factory import build_model, load_config, save_run_config


def parse_args():
    """Accept an optional extra YAML and key=value overrides."""
    parser = argparse.ArgumentParser(description="Train the KeyVPR SALAD model")
    parser.add_argument("--config", default=None, help="YAML merged onto config.yaml")
    parser.add_argument("overrides", nargs="*", help="Overrides such as training.lr=1e-4")
    return parser.parse_intermixed_args()


def main() -> None:
    """Fit one SALAD run and write checkpoints under logs/checkpoints."""
    args = parse_args()
    cfg = load_config("config.yaml", args.config, args.overrides)
    seed = getattr(cfg.training, "seed", None)
    if seed is not None:
        pl.seed_everything(int(seed), workers=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    label = cfg.wandb.run_name or cfg.model.type
    run_name = f"{label}_{timestamp}"
    datamodule = GSVCitiesDataModule(
        batch_size=cfg.training.batch_size,
        img_per_place=cfg.training.img_per_place,
        min_img_per_place=cfg.training.min_img_per_place,
        shuffle_all=False,
        random_sample_from_each_place=True,
        image_size=tuple(cfg.training.image_size),
        num_workers=cfg.training.num_workers,
        show_data_stats=True,
        val_set_names=list(cfg.training.val_set_names),
    )
    model = build_model(cfg)
    save_run_config(cfg, f"./logs/checkpoints/{run_name}")
    logger = WandbLogger(
        project=cfg.wandb.project,
        entity=cfg.wandb.entity or None,
        name=run_name,
        save_dir="./logs/",
        config=OmegaConf.to_container(cfg, resolve=True),
    )
    checkpoint_cb = pl.callbacks.ModelCheckpoint(
        dirpath=f"./logs/checkpoints/{run_name}",
        filename=f"{cfg.model.backbone.arch}_epoch{{epoch:02d}}_R1={{pitts30k_val/recall_at_1:.4f}}",
        auto_insert_metric_name=False,
        save_weights_only=True,
        monitor="pitts30k_val/recall_at_1",
        mode="max",
        save_top_k=cfg.training.save_top_k,
        save_last=True,
    )
    callbacks = [checkpoint_cb]
    patience = int(getattr(cfg.training, "early_stop_patience", 0))
    if patience > 0:
        callbacks.append(EarlyStopping(
            monitor="pitts30k_val/recall_at_1",
            patience=patience, mode="max", min_delta=0.0005, verbose=True,
        ))
    pl.Trainer(
        accelerator="gpu", devices=1, default_root_dir="./logs/",
        num_nodes=1, num_sanity_val_steps=0, precision=cfg.training.precision,
        max_epochs=cfg.training.max_epochs, check_val_every_n_epoch=1,
        limit_train_batches=cfg.training.get("limit_train_batches", 1.0),
        callbacks=callbacks, reload_dataloaders_every_n_epochs=1,
        log_every_n_steps=20, logger=logger,
    ).fit(model=model, datamodule=datamodule)


if __name__ == "__main__":
    main()
