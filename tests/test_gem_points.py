"""V3 and D1: G5 locations and training diagnostics."""
import torch

from models.gem_points import matched_random_points, pixel_seeds
from models.gem_stats import token_stats


def test_v3_g5_points_ignore_batching_order_and_global_randomness():
    images = torch.randn(8, 3, 70, 70)
    seeds = pixel_seeds(images)
    assert torch.equal(seeds, pixel_seeds(images.flip(0)).flip(0))
    mask = torch.ones(8, 6, dtype=torch.bool)
    full = matched_random_points(mask, (64, 64), 4, seeds=seeds)
    single = torch.cat([
        matched_random_points(mask[i:i + 1], (64, 64), 4, seeds=seeds[i:i + 1])
        for i in range(8)
    ])
    assert torch.equal(full, single)
    state = torch.random.get_rng_state()
    matched_random_points(mask, (64, 64), 4, seeds=seeds)
    assert torch.equal(state, torch.random.get_rng_state())
    assert full.min() >= 4 and full.max() <= 59


def test_d1_diagnostics_are_finite_for_normal_empty_and_collapsed_batches():
    images = torch.randn(3, 3, 28, 28)
    for tokens, mask, desc in [
        (torch.randn(3, 5, 768), torch.ones(3, 5, dtype=torch.bool), torch.randn(3, 768)),
        (torch.zeros(3, 5, 768), torch.zeros(3, 5, dtype=torch.bool), torch.ones(3, 768)),
        (torch.randn(3, 5, 768), torch.ones(3, 5, dtype=torch.bool), torch.full((3, 768), float("nan"))),
    ]:
        stats = token_stats("G2", tokens, mask, tokens, desc, images, 5)
        bad = not torch.isfinite(desc).all()
        assert stats["train/nonfinite"] == (768 * 3 if bad else 0)
        assert bad or all(torch.isfinite(torch.as_tensor(v)).all() for v in stats.values())
    collapsed = token_stats(
        "G2", torch.zeros(3, 5, 768), torch.ones(3, 5, dtype=torch.bool),
        torch.zeros(3, 5, 768), torch.ones(3, 768), images, 5,
    )
    assert collapsed["train/dead_channels"] == 768
