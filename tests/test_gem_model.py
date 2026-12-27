"""Tests for GemVPRModel gradients, configs, reload, and the paired report."""
from pathlib import Path

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from evalkit.gem_ckpt import load_gem_checkpoint
from evalkit.gem_report import compare_pair, mcnemar_p
from evalkit.salad_ckpt import load_salad_checkpoint
from utils.model_factory import build_model, load_config, save_run_config
from vpr_gem_model import GemVPRModel

CONFIGS = {path.name[:2].upper(): str(path) for path in Path("configs/gem").glob("*.yaml")}
LABELS = torch.tensor([0, 0, 1, 1])


def _images(count):
    """Return blocky images. SuperPoint finds almost no keypoints in noise."""
    return torch.randn(count, 3, 10, 10).repeat_interleave(7, 2).repeat_interleave(7, 3)


def _model(experiment, *overrides):
    """Build one experiment from its real config and the real weights."""
    cfg = load_config("config.yaml", CONFIGS[experiment], list(overrides))
    torch.manual_seed(0)
    return cfg, build_model(cfg)


@pytest.mark.parametrize("experiment", ["G1", "G2", "G3", "G4", "G5"])
def test_forward_and_gradients(experiment):
    _, model = _model(experiment)
    model.train()
    out = model(_images(4))
    assert isinstance(model, GemVPRModel) and out.shape == (4, 768)
    assert torch.allclose(out.norm(dim=-1), torch.ones(4), atol=1e-4)
    model._vpr_loss(out, LABELS)[0].backward()
    assert model.projection.linear.weight.grad.abs().sum() > 0
    assert model.gem.p.grad is not None
    if experiment == "G4":
        assert model.backbone is None
    else:
        blocks = model.backbone.model.blocks
        has_grad = [any(p.grad is not None for p in block.parameters()) for block in blocks]
        assert has_grad == [False] * 8 + [True] * 4
    if experiment == "G1":
        assert model.superpoint is None
    else:
        assert all(p.grad is None for p in model.superpoint.parameters())
        assert not any(p.requires_grad for p in model.superpoint.parameters())
        assert not model.superpoint.training


def test_descriptors_are_not_identical_at_initialization():
    _, model = _model("G2")
    with torch.no_grad():
        out = model.eval()(_images(4))
    assert (out @ out.T).fill_diagonal_(0).max() < 0.9999


def test_checkpoint_reload_keeps_output_and_keypoint_limit(tmp_path):
    cfg, model = _model("G3", "model.superpoint.max_keypoints=32")
    images = _images(2)
    save_run_config(cfg, tmp_path)
    torch.save({"state_dict": model.state_dict()}, tmp_path / "last.ckpt")
    restored = load_salad_checkpoint(str(tmp_path / "last.ckpt"), "cpu")
    assert isinstance(restored, GemVPRModel)
    assert restored.superpoint.max_keypoints == 32
    with torch.no_grad():
        assert torch.allclose(model.eval()(images), restored(images), atol=1e-6)


def test_gem_checkpoint_without_config_fails_loudly():
    with pytest.raises(FileNotFoundError):
        load_gem_checkpoint({"gem.p": torch.tensor(3.0)}, None, "cpu")
    with pytest.raises(ValueError):
        load_gem_checkpoint({}, OmegaConf.create({"model": {"type": "salad_sparse"}}), "cpu")


def test_paired_comparison_direction_and_p_value():
    ranks = {"A": np.array([1, 1, 1, 5]), "B": np.array([1, 2, 21, 1])}
    row = compare_pair(ranks, "A", "B")
    assert (row["gained"], row["lost"], row["diff"]) == (2, 1, 25.0)
    assert mcnemar_p(0, 0) == 1.0
    assert mcnemar_p(10, 0) == pytest.approx(2 / 1024)
