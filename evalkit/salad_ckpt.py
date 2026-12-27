"""Load a SALAD Lightning checkpoint for inference."""
from pathlib import Path

import torch
from omegaconf import OmegaConf

from evalkit.gem_ckpt import is_gem_state, load_gem_checkpoint
from utils.checkpoint import infer_salad_dims
from vpr_model import VPRModel

_SKIP_PREFIXES = ("depth_teacher.", "alignment_mlp.", "aggregator.predictor_head.")


def _saved_run_config(ckpt_path: str):
    """Load the run config written beside a checkpoint, if present."""
    saved = Path(ckpt_path).parent / "config.yaml"
    if saved.exists():
        return OmegaConf.load(saved)
    return None


def _model_cfg_from_checkpoint(ckpt_path: str, state: dict) -> dict:
    """Rebuild the model config for baseline, naive SuperPoint, or sparse runs."""
    dims = infer_salad_dims(state)
    saved = _saved_run_config(ckpt_path)
    if saved is not None and saved.model.get("type") in (
        "salad_baseline", "salad_superpoint", "salad_sparse"
    ):
        model_cfg = OmegaConf.to_container(saved.model, resolve=True)
        model_cfg["aggregator"] = {
            **dims,
            **dict(model_cfg.get("aggregator") or {}),
            "use_predictor_head": False,
        }
        if model_cfg.get("superpoint") is not None:
            model_cfg["superpoint"]["load_weights"] = False
        model_cfg["init_from"] = None
        model_cfg["init_aggregator_from"] = None
        return model_cfg

    is_sparse = any(k.startswith("projection.") for k in state)
    is_superpoint = any(k.startswith("superpoint.") for k in state)
    model_type = "salad_sparse" if is_sparse else (
        "salad_superpoint" if is_superpoint else "salad_baseline"
    )
    model_cfg = {
        "type": model_type,
        "backbone": {
            "arch": "dinov2_vitb14",
            "num_trainable_blocks": 4,
            "return_token": True,
            "norm_layer": True,
        },
        "aggregator": {**dims, "use_predictor_head": False},
        "experiment": "S4" if is_sparse else None,
        "freeze_backbone": is_sparse,
    }
    if is_superpoint or is_sparse:
        model_cfg["superpoint"] = {"load_weights": False}
    return model_cfg


def load_salad_checkpoint(ckpt_path: str, device: str = "cuda") -> torch.nn.Module:
    """Load a locally trained checkpoint and return an eval-mode module.

    Args:
        ckpt_path: Lightning ``.ckpt`` or a raw state dict.
        device: Torch device string.

    Returns:
        ``VPRModel``, or ``GemVPRModel`` for GeM runs, in eval mode.
    """
    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state = checkpoint.get("state_dict", checkpoint)
    if is_gem_state(state):
        return load_gem_checkpoint(state, _saved_run_config(ckpt_path), device)
    cfg = OmegaConf.create({
        "model": _model_cfg_from_checkpoint(ckpt_path, state),
        "loss": {
            "vpr_loss": "MultiSimilarityLoss",
            "miner": "MultiSimilarityMiner",
            "miner_margin": 0.1,
        },
        "training": {"faiss_gpu": False, "log_interval": 1000},
    })
    model = VPRModel(cfg)
    cleaned = {k: v for k, v in state.items() if not k.startswith(_SKIP_PREFIXES)}
    model.load_state_dict(cleaned, strict=True)
    return model.eval().to(device)
