"""N1-N3 and V2: native DINOv2 rows, SuperPoint x16, and no descriptor leak."""
from types import SimpleNamespace

import pytest
import torch
from omegaconf import OmegaConf

from models.gem_tokens import build_gem_tokens
from models.superpoint_ops import sample_dino
from tests.gem_helpers import fake_frontend

NATIVE = OmegaConf.create({"dino_l2": False, "sp_scale": 16.0})
UNIT = OmegaConf.create({"dino_l2": True, "sp_scale": 1.0})


def _stub(experiment, fusion=NATIVE, frontend=None):
    """Minimal stand-in for GemVPRModel used by the token builder."""
    return SimpleNamespace(
        experiment=experiment, training=False, superpoint=frontend or fake_frontend(),
        point_generator=torch.Generator().manual_seed(0),
        cfg=SimpleNamespace(model=OmegaConf.create({"fusion": fusion, "eval_points": "pixel_hash"})),
    )


def _inputs():
    torch.manual_seed(0)
    return torch.randn(2, 3, 70, 70), torch.randn(2, 768, 5, 5) * 5


def test_n1_native_rows_keep_their_length_and_unit_rows_do_not():
    images, patch = _inputs()
    native, mask = build_gem_tokens(_stub("G2"), images, patch)
    unit, _ = build_gem_tokens(_stub("G2", UNIT), images, patch)
    keypoints = fake_frontend().detect(images)[0]
    raw = sample_dino(patch, keypoints, 70, 70)
    assert torch.allclose(native[mask], raw[mask], atol=1e-5)
    assert torch.allclose(unit[mask].norm(dim=-1), torch.ones(int(mask.sum())), atol=1e-4)
    dense, _ = build_gem_tokens(_stub("G1"), images, patch)
    assert torch.allclose(dense, patch.flatten(2).transpose(1, 2), atol=1e-5)


def test_n2_superpoint_rows_are_scaled_exactly_once():
    images, patch = _inputs()
    native, mask = build_gem_tokens(_stub("G4"), images, patch)
    unit, _ = build_gem_tokens(_stub("G4", UNIT), images, patch)
    assert torch.allclose(native[mask].norm(dim=-1), torch.full((int(mask.sum()),), 16.0), atol=1e-3)
    assert torch.allclose(unit[mask].norm(dim=-1), torch.ones(int(mask.sum())), atol=1e-4)


@pytest.mark.parametrize("fusion", [NATIVE, UNIT])
def test_n3_g3_rows_line_up_with_g2_and_g4(fusion):
    images, patch = _inputs()
    g2, _ = build_gem_tokens(_stub("G2", fusion), images, patch)
    g3, _ = build_gem_tokens(_stub("G3", fusion), images, patch)
    g4, _ = build_gem_tokens(_stub("G4", fusion), images, patch)
    assert torch.equal(g3[..., :768], g2) and torch.equal(g3[..., 768:], g4)


def test_v2_superpoint_descriptors_do_not_reach_g2_or_g5():
    images, patch = _inputs()
    other = fake_frontend()
    original = other.detector
    other.detector = lambda gray: (lambda k, d, m: (k, d * 3 + 1, m))(*original(gray))
    for experiment in ("G2", "G5"):
        a, _ = build_gem_tokens(_stub(experiment), images, patch)
        b, _ = build_gem_tokens(_stub(experiment, frontend=other), images, patch)
        assert torch.equal(a, b)
