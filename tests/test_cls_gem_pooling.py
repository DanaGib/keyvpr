"""CLS appending, masking, GeM arithmetic, and negative values in P1.2."""
import pytest
import torch
import torch.nn.functional as F

from models.aggregators.gem import MaskedGeM
from models.cls_gem_runs import CAPS
from models.cls_gem_tokens import append_cls, pool_descriptor
from models.frozen_official_rows import select_gem_rows
from tests.cls_gem_helpers import SignedDino, build, detector
from tests.gem_helpers import blocky_images


def _inputs(cap, counts=(300, 40)):
    """Return images, detector, sampled rows, mask, and CLS."""
    images, frontend = blocky_images(len(counts)), detector(counts)
    patch, cls = SignedDino()(images)
    rows, mask = select_gem_rows("T2", cap, images, patch, frontend)
    return images, frontend, rows, mask, cls


def _manual_gem(tokens):
    """GeM with p = 3 over valid tokens ``[N, C]`` only."""
    return tokens.clamp_min(1e-6).pow(3).mean(dim=0).pow(1 / 3)


@pytest.mark.parametrize("cap", CAPS)
def test_cls_is_appended_once_after_unchanged_rows(cap):
    """One token and one valid entry follow the T2 rows."""
    _, _, rows, mask, cls = _inputs(cap)
    tokens, valid = append_cls(rows, mask, cls)
    assert tokens.shape == (2, cap + 1, 768) and valid.shape == (2, cap + 1)
    assert torch.equal(tokens[:, :cap], rows) and torch.equal(valid[:, :cap], mask)
    assert torch.equal(tokens[:, cap], cls) and valid[:, cap].all()
    assert (valid.sum(1) == mask.sum(1) + 1).all()


@pytest.mark.parametrize("cap", CAPS)
def test_output_matches_gem_over_valid_keypoints_plus_cls(cap):
    """The mean divides by n + 1, where n is the valid keypoint count."""
    images, frontend, rows, mask, cls = _inputs(cap)
    out = build(f"P1_2_k{cap}", superpoint=frontend)(images)
    for i in range(2):
        valid = torch.cat([rows[i][mask[i]], cls[i:i + 1]])
        expected = F.normalize(_manual_gem(valid), dim=0)
        assert torch.allclose(out[i], expected, atol=1e-5)


def test_unsaturated_images_ignore_the_cap():
    """With 40 keypoints every cap gives the same descriptor."""
    images, frontend = blocky_images(1), detector((40,))
    outs = [build(f"P1_2_k{cap}", superpoint=frontend)(images) for cap in CAPS]
    assert all(torch.allclose(outs[0], out, atol=1e-6) for out in outs[1:])


def test_padding_and_batching_do_not_change_the_output():
    """Masked slots are ignored and images do not interact."""
    images, _, rows, mask, cls = _inputs(128)
    gem = MaskedGeM(p_init=3.0)
    noisy = torch.where(mask[..., None], rows, torch.full_like(rows, 100.0))
    clean = pool_descriptor("before", gem, rows, mask, cls)
    assert torch.equal(clean, pool_descriptor("before", gem, noisy, mask, cls))
    model = build("P1_2_k128", superpoint=detector())
    alone = torch.cat([model(images[i:i + 1]) for i in range(2)])
    assert torch.allclose(model(images), alone, atol=1e-5)


@pytest.mark.parametrize("counts", [(0,), (0, 30)])
def test_zero_keypoints_gives_clamped_cls(counts):
    """Without keypoints P1.2 is the normalized, clamped CLS."""
    images, frontend, _, _, cls = _inputs(64, counts)
    out = build("P1_2_k64", superpoint=frontend)(images)
    assert torch.isfinite(out).all()
    assert torch.allclose(out.norm(dim=-1), torch.ones(len(counts)), atol=1e-5)
    expected = F.normalize(cls[0].clamp_min(1e-6), dim=0)
    assert torch.allclose(out[0], expected, atol=1e-5)
    assert not torch.allclose(out[0], F.normalize(cls[0], dim=0), atol=1e-3)


def test_negative_cls_survives_only_outside_gem():
    """P1.1 and post-GeM keep signs. P1.2 clamps them."""
    images = blocky_images(2)
    negative = SignedDino()(images)[1] < 0
    assert negative.any()
    assert (build("P1_1")(images)[negative] < 0).all()
    for name in ("T1_cls", "T2_k64_cls"):
        assert (build(name)(images)[:, 768:][negative] < 0).all()
    assert (build("P1_2_k64")(images) >= 0).all()
