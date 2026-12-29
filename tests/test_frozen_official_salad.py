"""Official SALAD-head trials: dense T1, sampled T2, and Sinkhorn fill."""
import torch

from models.frozen_official_runs import Run
from models.frozen_official_salad import OfficialSalad
from models.salad_fill import fill_native_tokens
from tests.frozen_official_helpers import FakeDino, tiny_salad
from tests.gem_helpers import blocky_images, fake_frontend


def test_salad_t1_matches_dense_head_and_is_frozen():
    dino, head = FakeDino(), tiny_salad()
    model = OfficialSalad(Run("salad_T1"), dino, head, None)
    images = blocky_images(2)
    patch, cls = dino(images)
    expected = head((patch, cls))
    out = model(images)
    assert out.shape == (2, 2 * 4 + 3)
    assert torch.allclose(out, expected, atol=1e-5)
    assert torch.allclose(out.norm(dim=-1), torch.ones(2), atol=1e-5)
    assert not any(param.requires_grad for param in model.parameters())


def test_salad_t2_fills_short_images_with_native_rows():
    dino, head = FakeDino(), tiny_salad()
    frontend = fake_frontend((1, 0), 4)
    model = OfficialSalad(Run("salad_T2", 256), dino, head, frontend)
    images = blocky_images(2)
    out = model(images)
    assert out.shape[0] == 2
    assert torch.isfinite(out).all()
    assert model.fill_rate == 1.0
    patch, _ = dino(images)
    tokens = torch.zeros(1, 2, 768)
    mask = torch.tensor([[True, False]])
    filled, filled_mask, fallback = fill_native_tokens(
        tokens, mask, patch[:1], (70, 70), torch.zeros(1, 2, 2), min_tokens=3
    )
    assert bool(fallback[0]) and int(filled_mask.sum()) == 3
    assert not torch.allclose(filled[0, filled_mask[0]].norm(dim=-1), torch.ones(3))


def test_salad_t2_does_not_concat_superpoint_descriptors():
    model = OfficialSalad(
        Run("salad_T2", 256), FakeDino(), tiny_salad(), fake_frontend((4, 4), 6)
    )
    images = blocky_images(2)
    patch, _ = model.dino(images)
    from models.frozen_official_rows import sampled_rows

    rows, _, _ = sampled_rows(images, patch, model.superpoint, 256, False)
    assert rows.shape[-1] == 768
