"""Sparse Sinkhorn coverage for short, exact, and mixed keypoint counts."""
import torch

from models.aggregators.salad import SALAD
from models.sparse_tokens import supplement_to_min_tokens, unused_patch_centers


def _salad():
    return SALAD(
        num_channels=8, num_clusters=4, cluster_dim=3, token_dim=2,
        dropout=0.0, use_predictor_head=False,
    ).eval()


def test_k_zero_supplements_then_aggregates():
    tokens = torch.zeros(1, 6, 8)
    mask = torch.zeros(1, 6, dtype=torch.bool)
    patch = torch.randn(1, 8, 4, 4)
    filled, filled_mask, fallback = supplement_to_min_tokens(
        tokens, mask, patch, (56, 56), min_tokens=5
    )
    assert bool(fallback[0])
    assert int(filled_mask.sum()) == 5
    out = _salad().forward_sparse(filled, filled_mask, torch.randn(1, 8))
    assert torch.isfinite(out).all()
    assert torch.allclose(out.norm(dim=-1), torch.ones(1), atol=1e-5)


def test_k_equal_to_clusters_is_supplemented():
    tokens = torch.randn(1, 4, 8)
    mask = torch.ones(1, 4, dtype=torch.bool)
    patch = torch.randn(1, 8, 4, 4)
    filled, filled_mask, fallback = supplement_to_min_tokens(
        tokens, mask, patch, (56, 56), min_tokens=5
    )
    assert bool(fallback[0]) and int(filled_mask.sum()) == 5
    out = _salad().forward_sparse(filled, filled_mask, torch.randn(1, 8))
    assert torch.isfinite(out).all()


def test_mixed_k_in_one_batch():
    tokens = torch.randn(2, 6, 8)
    mask = torch.tensor([[True, True, False, False, False, False],
                         [True, True, True, True, True, True]])
    patch = torch.randn(2, 8, 4, 4)
    filled, filled_mask, fallback = supplement_to_min_tokens(
        tokens, mask, patch, (56, 56), min_tokens=5
    )
    assert bool(fallback[0]) and not bool(fallback[1])
    out = _salad().forward_sparse(filled, filled_mask, torch.randn(2, 8))
    assert out.shape[0] == 2
    assert torch.allclose(out.norm(dim=-1), torch.ones(2), atol=1e-5)


def test_supplement_skips_occupied_patch_centers():
    keypoints = torch.tensor([[2.0, 2.0]])
    mask = torch.tensor([True])
    unused = unused_patch_centers(keypoints, mask, 56, 56)
    occupied = torch.tensor([2.0, 2.0])
    assert not torch.any(torch.all(unused == occupied, dim=-1))
