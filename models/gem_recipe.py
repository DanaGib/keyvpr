"""Named GeM recipes: encoder freezing and feature scaling, checked together."""
from typing import Dict, Tuple

from omegaconf import DictConfig, OmegaConf

# name: (freeze DINOv2, trainable blocks, L2 each DINOv2 row, SuperPoint scale)
RECIPES: Dict[str, Tuple[bool, int, bool, float]] = {
    "native16": (True, 0, False, 16.0),  # primary: native DINOv2, SuperPoint x16
    "unit": (True, 0, True, 1.0),  # optional: both streams at length 1
    "native1": (True, 0, False, 1.0),  # optional: isolates the x16
    "ft4unit": (False, 4, True, 1.0),  # historical runs of 27 Dec
}
_FUSION_KEYS = {"dino_l2", "sp_scale"}
_SUPERPOINT_KEYS = {
    "weights_path", "max_keypoints", "nms_radius", "score_threshold", "border",
    "load_weights",
}
_EVAL_POINTS = {"pixel_hash", "legacy_checksum"}


def _settings(model: DictConfig) -> Tuple:
    """Return the recipe tuple described by a model config."""
    fusion = model.fusion
    return (
        bool(model.get("freeze_backbone", False)),
        int(model.backbone.get("num_trainable_blocks", 4)),
        bool(fusion.dino_l2),
        float(fusion.sp_scale),
    )


def recipe_name(model: DictConfig) -> str:
    """Return the recipe name of a model config.

    Raises:
        ValueError: If the settings match no recipe, or a key is unknown.
    """
    if model.get("fusion") is None:
        raise ValueError("GeM configs need model.fusion. See configs/gem/*.yaml.")
    for block, allowed in (("fusion", _FUSION_KEYS), ("superpoint", _SUPERPOINT_KEYS)):
        unknown = set(dict(model.get(block) or {})) - allowed
        if unknown:
            raise ValueError(f"Unknown model.{block} keys: {sorted(unknown)}")
    if model.get("eval_points", "pixel_hash") not in _EVAL_POINTS:
        raise ValueError(f"model.eval_points must be one of {sorted(_EVAL_POINTS)}")
    settings = _settings(model)
    for name, recipe in RECIPES.items():
        if settings == recipe:
            return name
    options = ", ".join(f"{n}={r}" for n, r in RECIPES.items())
    raise ValueError(f"Settings {settings} match no recipe. Options: {options}")


def apply_legacy_recipe(cfg: DictConfig) -> DictConfig:
    """Fill in the historical recipe when an old run config has none.

    Old runs predate ``model.fusion``. They are accepted only when the config
    proves the historical setup, because frozen and fine-tuned weights look
    identical.

    Raises:
        ValueError: If a config without a recipe is ambiguous.
    """
    model = cfg.model
    if model.get("fusion") is None:
        proven = (
            model.get("freeze_backbone") is None
            and int(model.backbone.get("num_trainable_blocks", 4)) == 4
        )
        if not proven:
            raise ValueError("This GeM run config has no recipe and is ambiguous.")
        model.freeze_backbone = False
        model.fusion = OmegaConf.create({"dino_l2": True, "sp_scale": 1.0})
        model.eval_points = "legacy_checksum"
    recipe_name(model)
    return cfg
