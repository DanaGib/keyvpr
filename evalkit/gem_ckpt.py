"""Load a G1-G5 GeM Lightning checkpoint for inference."""
from typing import Mapping, Optional

import torch
from omegaconf import DictConfig, OmegaConf

from models.gem_recipe import apply_legacy_recipe
from vpr_gem_model import GemVPRModel


def is_gem_state(state: Mapping[str, torch.Tensor]) -> bool:
    """Return True when a state dict was saved by ``GemVPRModel``."""
    return "gem.p" in state


def load_gem_checkpoint(
    state: Mapping[str, torch.Tensor],
    saved_cfg: Optional[DictConfig],
    device: str = "cuda",
) -> GemVPRModel:
    """Rebuild a GeM model from its weights and saved run config.

    Args:
        state: Model state dict.
        saved_cfg: The ``config.yaml`` written beside the checkpoint. It is
            required because G2 and G5 have identical weight shapes, and the
            keypoint limit is not stored in the weights.
        device: Torch device string.

    Returns:
        ``GemVPRModel`` in eval mode on ``device``.

    Raises:
        FileNotFoundError: If the run config is missing.
        ValueError: If the run config does not describe a GeM model.
    """
    if saved_cfg is None:
        raise FileNotFoundError(
            "A GeM checkpoint needs the config.yaml saved in its run directory."
        )
    if saved_cfg.model.get("type") != "gem":
        raise ValueError(
            f"GeM weights found, but the run config has type {saved_cfg.model.type!r}"
        )
    cfg = OmegaConf.create(OmegaConf.to_container(saved_cfg, resolve=True))
    apply_legacy_recipe(cfg)  # Old runs predate the recipe fields.
    if cfg.model.get("superpoint") is not None:
        cfg.model.superpoint.load_weights = False  # Already in the checkpoint.
    model = GemVPRModel(cfg)
    model.load_state_dict(state, strict=True)
    return model.eval().to(device)
