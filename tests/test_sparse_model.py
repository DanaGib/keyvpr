"""Tests for frozen sparse SALAD construction, gradients, and reload."""
import torch
from omegaconf import OmegaConf

from models.projection import TokenProjection
from vpr_model import VPRModel


def _tiny_sparse_cfg(experiment: str = "S4"):
    """Build a small salad_sparse config that does not download SuperPoint."""
    return OmegaConf.create({
        "model": {
            "type": "salad_sparse",
            "experiment": experiment,
            "freeze_backbone": True,
            "init_from": None,
            "backbone": {
                "arch": "dinov2_vitb14",
                "return_token": True,
                "norm_layer": True,
            },
            "aggregator": {
                "num_channels": 768,
                "num_clusters": 2,
                "cluster_dim": 8,
                "token_dim": 4,
                "use_predictor_head": False,
            },
            "projection": {"in_dim": 1024 if experiment != "S1" else 768, "out_dim": 768},
            "superpoint": {"load_weights": False, "max_keypoints": 16, "border": 4},
        },
        "loss": {
            "vpr_loss": "MultiSimilarityLoss",
            "miner": "MultiSimilarityMiner",
            "miner_margin": 0.1,
        },
        "training": {"faiss_gpu": False, "log_interval": 1000},
    })


def test_s1_identity_projection_starts_close_to_dense_head():
    proj = TokenProjection(8, 8, identity_if_square=True)
    tokens = torch.randn(2, 5, 8)
    assert torch.allclose(proj(tokens), tokens, atol=1e-6)


def test_sparse_train_step_freezes_backbone_and_updates_head():
    torch.manual_seed(0)
    model = VPRModel(_tiny_sparse_cfg("S1"))
    model.train()
    images = torch.randn(4, 3, 42, 42)
    labels = torch.tensor([0, 0, 1, 1])
    before = {k: v.detach().clone() for k, v in model.backbone.state_dict().items()}
    desc = model(images)
    assert desc.shape[-1] == 2 * 8 + 4
    assert torch.allclose(desc.norm(dim=-1), torch.ones(4), atol=1e-4)
    loss, _ = model._vpr_loss(desc, labels)
    loss.backward()
    assert all(p.grad is None for p in model.backbone.parameters())
    assert any(p.grad is not None for p in model.aggregator.parameters())
    assert any(p.grad is not None for p in model.projection.parameters())
    for key, value in model.backbone.state_dict().items():
        assert torch.equal(value, before[key])


def test_s4_forward_is_finite_and_unit_norm():
    torch.manual_seed(0)
    model = VPRModel(_tiny_sparse_cfg("S4")).eval()
    images = torch.randn(2, 3, 70, 70)
    with torch.no_grad():
        desc = model(images)
        with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            mixed = model(images.float())
    assert desc.shape[-1] == 2 * 8 + 4
    assert torch.isfinite(desc).all()
    assert torch.allclose(desc.norm(dim=-1), torch.ones(2), atol=1e-4)
    assert torch.isfinite(mixed.float()).all()


def test_checkpoint_reload_round_trip(tmp_path):
    cfg = _tiny_sparse_cfg("S1")
    model = VPRModel(cfg).eval()
    images = torch.randn(2, 3, 42, 42)
    with torch.no_grad():
        expected = model(images)
    path = tmp_path / "sparse.ckpt"
    torch.save({"state_dict": model.state_dict()}, path)
    restored = VPRModel(cfg).eval()
    restored.load_state_dict(torch.load(path, map_location="cpu")["state_dict"], strict=True)
    with torch.no_grad():
        actual = restored(images)
    assert torch.allclose(expected, actual, atol=1e-5)
