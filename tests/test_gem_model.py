"""F1, F4, V1 and C1: freezing, historical gradients, unused branches, reload."""
import pytest
import torch
from omegaconf import OmegaConf

from evalkit.gem_ckpt import load_gem_checkpoint
from evalkit.salad_ckpt import load_salad_checkpoint
from tests.gem_helpers import UNIT, blocky_images, gem_model
from utils.model_factory import build_model, load_config, save_run_config
from vpr_gem_model import GemVPRModel

LABELS = torch.tensor([0, 0, 1, 1])
FT4 = UNIT + ("model.freeze_backbone=false", "model.backbone.num_trainable_blocks=4")


@pytest.mark.parametrize("experiment", ["G1", "G2", "G3", "G4", "G5"])
def test_f1_encoders_stay_frozen_after_train(experiment):
    model = gem_model(experiment)
    model.train()
    for encoder in (model.backbone, model.superpoint):
        if encoder is None:
            continue
        assert not encoder.training
        assert not any(p.requires_grad for p in encoder.parameters())


def test_f4_historical_recipe_trains_only_the_last_four_blocks():
    model = gem_model("G2", *FT4)
    model.train()
    out = model(blocky_images(4))
    model._vpr_loss(out, LABELS)[0].backward()
    blocks = model.backbone.model.blocks
    has_grad = [any(p.grad is not None for p in block.parameters()) for block in blocks]
    assert has_grad == [False] * 8 + [True] * 4


def test_v1_unused_branches_are_not_built():
    g1, g4 = gem_model("G1"), gem_model("G4")
    assert g1.superpoint is None and g1.backbone is not None
    assert g4.backbone is None and g4.superpoint is not None
    assert g1.last_fallback_rate is None and g4.last_fallback_rate is None
    with torch.no_grad():
        assert gem_model("G2").eval()(blocky_images(2)).shape == (2, 768)


def test_c1_checkpoint_reload_keeps_output_and_keypoint_limit(tmp_path):
    cfg = load_config("config.yaml", "configs/gem/g3_concat.yaml", ["model.superpoint.max_keypoints=32"])
    torch.manual_seed(0)
    model = build_model(cfg)
    images = blocky_images(2)
    save_run_config(cfg, tmp_path)
    torch.save({"state_dict": model.state_dict()}, tmp_path / "last.ckpt")
    restored = load_salad_checkpoint(str(tmp_path / "last.ckpt"), "cpu")
    assert isinstance(restored, GemVPRModel) and restored.recipe == "native16"
    assert restored.superpoint.max_keypoints == 32
    with torch.no_grad():
        assert torch.allclose(model.eval()(images), restored(images), atol=1e-6)


def test_gem_checkpoint_without_config_fails_loudly():
    with pytest.raises(FileNotFoundError):
        load_gem_checkpoint({"gem.p": torch.tensor(3.0)}, None, "cpu")
    with pytest.raises(ValueError):
        load_gem_checkpoint({}, OmegaConf.create({"model": {"type": "salad_sparse"}}), "cpu")


def test_descriptors_are_not_identical_at_initialization():
    with torch.no_grad():
        out = gem_model("G2").eval()(blocky_images(4))
    assert (out @ out.T).fill_diagonal_(0).max() < 0.9999
