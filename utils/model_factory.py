"""Config loading and model construction."""
from pathlib import Path
from typing import List, Optional

import pytorch_lightning as pl
from omegaconf import DictConfig, OmegaConf

RUN_CONFIG_NAME = "config.yaml"


def load_config(
    base_path: str = "config.yaml",
    extra_path: Optional[str] = None,
    overrides: Optional[List[str]] = None,
) -> DictConfig:
    """Merge a base YAML, an optional extra YAML, then dotlist overrides.

    Args:
        base_path: Path to the base config.
        extra_path: Optional YAML merged on top of the base.
        overrides: ``key=value`` strings applied last.

    Returns:
        The merged OmegaConf config.

    Raises:
        FileNotFoundError: If a given YAML path does not exist.
    """
    for path in (base_path, extra_path):
        if path is not None and not Path(path).exists():
            raise FileNotFoundError(f"Config file not found: {path}")
    cfg = OmegaConf.load(base_path)
    if extra_path:
        cfg = OmegaConf.merge(cfg, OmegaConf.load(extra_path))
    if overrides:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(list(overrides)))
    return cfg


def build_model(cfg: DictConfig) -> pl.LightningModule:
    """Build the training module described by ``cfg``.

    Args:
        cfg: Resolved training config. ``model.type: gem`` selects the G1-G5
            GeM experiments. Every other type is a SALAD variant.

    Returns:
        A ``GemVPRModel`` or ``VPRModel`` Lightning module.
    """
    if cfg.model.type == "gem":
        from vpr_gem_model import GemVPRModel

        return GemVPRModel(cfg)
    from vpr_model import VPRModel

    return VPRModel(cfg)


def save_run_config(cfg: DictConfig, run_dir: str) -> Path:
    """Write the resolved config beside a run's checkpoints.

    Args:
        cfg: Config to persist.
        run_dir: Checkpoint directory for this run.

    Returns:
        Path of the written YAML file.
    """
    out = Path(run_dir) / RUN_CONFIG_NAME
    out.parent.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(cfg, out, resolve=True)
    return out
