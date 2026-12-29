"""Official SALAD DINOv2 GeM trials: T1-T3, caps, T3 scale, and CLS-on."""
import pytest
import torch

from models.frozen_official_gem import OfficialGeM
from models.frozen_official_rows import select_gem_rows
from models.frozen_official_runs import CAPS, gem_runs
from models.superpoint_ops import sample_dino
from tests.frozen_official_helpers import FakeDino
from tests.gem_helpers import blocky_images, fake_frontend


def _model(run, frontend=None):
    return OfficialGeM(run, FakeDino(), frontend or fake_frontend())


@pytest.mark.parametrize("run", gem_runs(), ids=lambda run: run.name)
def test_gem_descriptors_are_unit_and_frozen(run):
    out = _model(run)(blocky_images(2))
    width = 1024 if run.trial == "T3" else 768
    if run.use_cls:
        width += 768
    assert out.shape == (2, width)
    assert torch.allclose(out.norm(dim=-1), torch.ones(2), atol=1e-5)
    assert not any(param.requires_grad for param in _model(run).parameters())


def test_t3_appends_superpoint_times_16_at_both_caps():
    images = blocky_images(2)
    frontend = fake_frontend()
    patch = FakeDino()(images)[0]
    for cap in CAPS:
        t2, mask = select_gem_rows("T2", cap, images, patch, frontend)
        t3, _ = select_gem_rows("T3", cap, images, patch, frontend)
        descriptors = frontend.detect(images)[1][:, :cap]
        expected = torch.cat([t2, descriptors * mask[..., None] * 16], dim=-1)
        assert torch.equal(t3, expected)


def test_smaller_cap_is_a_prefix_of_the_larger_cap():
    images = blocky_images(2)
    frontend = fake_frontend((600, 100), 600)
    patch = FakeDino()(images)[0]
    full, full_mask = select_gem_rows("T2", 1536, images, patch, frontend)
    rows, mask = select_gem_rows("T2", 256, images, patch, frontend)
    assert mask.sum(dim=1).tolist() == [256, 100]
    assert torch.equal(rows, full[:, :256]) and full_mask.sum() == 700


def test_cls_is_concatenated_after_gem_without_separate_l2():
    run = next(item for item in gem_runs() if item.name == "T1_cls")
    model = _model(run)
    images = blocky_images(2)
    patch, cls = model.dino(images)
    rows, mask = select_gem_rows("T1", None, images, patch, None)
    pooled = model.gem(rows, mask)
    expected = torch.nn.functional.normalize(torch.cat([pooled, cls], dim=-1), p=2, dim=-1)
    assert torch.allclose(model(images), expected, atol=1e-5)
    assert not torch.allclose(cls.norm(dim=-1), torch.ones(2), atol=1e-3)


def test_t2_rows_keep_native_dino_scale():
    images = blocky_images(2)
    frontend = fake_frontend()
    patch = FakeDino()(images)[0]
    rows, mask = select_gem_rows("T2", 1536, images, patch, frontend)
    points = frontend.detect(images)[0][:, :1536]
    sampled = sample_dino(patch, points, 70, 70)
    assert torch.equal(rows[mask], sampled[mask])
