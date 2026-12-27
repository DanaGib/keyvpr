"""Construct SALAD, SuperPoint, and sparse experiment modules."""
from omegaconf import DictConfig

from models import helper
from models.projection import TokenProjection
from models.superpoint import SuperPointFrontend


def build_backbone(cfg: DictConfig):
    """Build a trainable or fully frozen DINOv2 backbone."""
    bb = cfg.model.backbone
    freeze = bool(cfg.model.get("freeze_backbone", False)) or cfg.model.type == "salad_sparse"
    return helper.get_backbone(bb.arch, {
        "num_trainable_blocks": bb.get("num_trainable_blocks", 4),
        "return_token": bb.return_token,
        "norm_layer": bb.norm_layer,
        "freeze": freeze,
    })


def build_superpoint(cfg: DictConfig):
    """Build the frozen SuperPoint detector when the experiment needs it."""
    experiment = str(cfg.model.get("experiment", "")).upper()
    needs = cfg.model.type == "salad_superpoint" or experiment in ("S2", "S3", "S4", "S5")
    if not needs:
        return None
    sp = dict(cfg.model.get("superpoint") or {})
    load_weights = bool(sp.pop("load_weights", True))
    return SuperPointFrontend(load_weights=load_weights, **sp)


def build_projection(cfg: DictConfig):
    """Build the token projection for sparse experiments."""
    if cfg.model.type != "salad_sparse":
        return None
    experiment = str(cfg.model.get("experiment", "S4")).upper()
    proj = dict(cfg.model.get("projection") or {})
    in_dim = int(proj.get("in_dim", 768 if experiment == "S1" else 1024))
    out_dim = int(proj.get("out_dim", 768))
    identity = experiment == "S1"
    return TokenProjection(in_dim, out_dim, identity_if_square=identity)


def freeze_module(module) -> None:
    """Freeze parameters and keep the module in eval mode."""
    if module is None:
        return
    module.requires_grad_(False)
    module.eval()
    if hasattr(module, "train"):
        module.train(False)
