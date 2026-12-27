"""R1-R3 and C2: recipe validation and the historical-checkpoint rule."""
import pytest
from omegaconf import OmegaConf

from models.gem_recipe import apply_legacy_recipe, recipe_name
from tests.gem_helpers import CONFIGS
from utils.model_factory import load_config


def _model_cfg(experiment, *overrides):
    return load_config("config.yaml", CONFIGS[experiment], list(overrides)).model


@pytest.mark.parametrize("experiment", sorted(CONFIGS))
def test_r1_every_yaml_resolves_to_native16(experiment):
    assert recipe_name(_model_cfg(experiment)) == "native16"


@pytest.mark.parametrize("overrides,expected", [
    (("model.fusion.dino_l2=true", "model.fusion.sp_scale=1.0"), "unit"),
    (("model.fusion.sp_scale=1.0",), "native1"),
    (("model.fusion.dino_l2=true", "model.fusion.sp_scale=1.0",
      "model.freeze_backbone=false", "model.backbone.num_trainable_blocks=4"), "ft4unit"),
])
def test_r1_optional_recipes_resolve(overrides, expected):
    assert recipe_name(_model_cfg("G3", *overrides)) == expected


@pytest.mark.parametrize("overrides", [
    ("model.freeze_backbone=false",),  # unfrozen with 0 blocks
    ("model.freeze_backbone=false", "model.backbone.num_trainable_blocks=2"),
    ("model.fusion.sp_scale=4.0",),
    ("model.fusion.dino_l2=true",),
])
def test_r2_unlisted_combinations_raise(overrides):
    with pytest.raises(ValueError, match="no recipe"):
        recipe_name(_model_cfg("G2", *overrides))


def test_r2_missing_fusion_raises_for_training():
    cfg = _model_cfg("G2")
    del cfg["fusion"]
    with pytest.raises(ValueError, match="fusion"):
        recipe_name(cfg)


@pytest.mark.parametrize("override", [
    "model.superpoint.desc_scale=16", "model.fusion.scale=16", "model.eval_points=other",
])
def test_r3_unknown_keys_raise(override):
    with pytest.raises(ValueError):
        recipe_name(_model_cfg("G5", override))


def test_c2_old_config_resolves_to_ft4unit_and_ambiguous_raises():
    legacy = OmegaConf.create({"model": {
        "type": "gem", "experiment": "G2",
        "backbone": {"arch": "dinov2_vitb14", "num_trainable_blocks": 4},
    }})
    cfg = apply_legacy_recipe(legacy)
    assert recipe_name(cfg.model) == "ft4unit"
    assert cfg.model.eval_points == "legacy_checksum"
    ambiguous = OmegaConf.create({"model": {
        "type": "gem", "experiment": "G2",
        "backbone": {"arch": "dinov2_vitb14", "num_trainable_blocks": 0},
    }})
    with pytest.raises(ValueError, match="ambiguous"):
        apply_legacy_recipe(ambiguous)
