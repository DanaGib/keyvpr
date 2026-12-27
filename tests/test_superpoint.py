"""Unit tests for SuperPoint sampling, sparse fusion, and SALAD assignment."""
import torch
import torch.nn.functional as F

from models.aggregators.salad import SALAD
from models.aggregators.salad_sparse import masked_assignment
from models.sparse_tokens import (
    fuse_context_and_local,
    l2_rows,
    supplement_to_min_tokens,
    uniform_keypoints,
)
from models.superpoint import SuperPointFrontend, superpoint_gray, zero_border
from models.superpoint_ops import pixel_index_to_patch_coord, sample_dino


class _FakeDetector:
    """Return fixed keypoints so tests do not load SuperPoint weights."""

    def __init__(self, keypoints, descriptors, mask):
        self.keypoints = keypoints
        self.descriptors = descriptors
        self.mask = mask

    def __call__(self, gray):
        batch = gray.shape[0]
        return (
            self.keypoints.expand(batch, -1, -1).clone(),
            self.descriptors.expand(batch, -1, -1).clone(),
            self.mask.expand(batch, -1).clone(),
        )


def test_eval_crop_keeps_keypoint_coordinates():
    images = torch.zeros(1, 3, 322, 322)
    gray, crop_hw = superpoint_gray(images)
    assert crop_hw == (320, 320)
    assert gray.shape[-2:] == (320, 320)
    assert float(gray.min()) >= 0.0 and float(gray.max()) <= 1.0


def test_border_and_threshold_mark_slots_invalid():
    scores = torch.zeros(1, 16, 16)
    scores[0, 1, 8] = 0.9
    scores[0, 8, 8] = 0.004
    scores[0, 8, 9] = 0.9
    scores = zero_border(scores, border=4)
    assert scores[0, 1, 8] == 0
    assert scores[0, 8, 8] <= 0.005
    assert scores[0, 8, 9] == 0.9


def test_patch_center_sanity_for_pixel_80_122():
    assert abs(pixel_index_to_patch_coord(80) - 5.25) < 1e-6
    assert abs(pixel_index_to_patch_coord(122) - 8.25) < 1e-6


def test_dino_sample_matches_pixel_center_grid_sample():
    feats = torch.randn(1, 8, 4, 4)
    keypoints = torch.tensor([[[7.0, 9.0]]])
    sampled = sample_dino(feats, keypoints, height=16, width=16)
    grid = torch.tensor([[[[2 * (7.0 + 0.5) / 16 - 1, 2 * (9.0 + 0.5) / 16 - 1]]]])
    expected = F.grid_sample(
        feats, grid, mode="bilinear", align_corners=False, padding_mode="border"
    )
    assert torch.allclose(sampled[0, 0], expected[0, :, 0, 0], atol=1e-5)


def test_l2_fusion_and_zero_local_channels():
    context = torch.randn(1, 3, 8)
    local = F.normalize(torch.randn(1, 3, 4), dim=-1)
    mask = torch.tensor([[True, True, False]])
    fused = fuse_context_and_local(context, local, mask, zero_local=False)
    assert fused.shape == (1, 3, 12)
    assert torch.allclose(fused[0, :2, :8].norm(dim=-1), torch.ones(2), atol=1e-5)
    assert torch.allclose(fused[0, :2, 8:].norm(dim=-1), torch.ones(2), atol=1e-5)
    zeroed = fuse_context_and_local(context, local, mask, zero_local=True)
    assert torch.count_nonzero(zeroed[0, :, 8:]) == 0
    assert torch.count_nonzero(fused[0, 2]) == 0


def test_supplement_reaches_sinkhorn_minimum():
    tokens = torch.randn(2, 8, 12)
    mask = torch.zeros(2, 8, dtype=torch.bool)
    mask[0, :3] = True
    mask[1, :8] = True
    patch = torch.randn(2, 8, 4, 4)
    out, out_mask, fallback = supplement_to_min_tokens(
        tokens, mask, patch, (56, 56), min_tokens=5
    )
    assert bool(fallback[0]) and not bool(fallback[1])
    assert int(out_mask[0].sum()) == 5
    assert int(out_mask[1].sum()) == 8
    assert torch.equal(out[1], tokens[1])


def test_padding_does_not_change_sparse_descriptor():
    torch.manual_seed(0)
    salad = SALAD(
        num_channels=16, num_clusters=4, cluster_dim=8, token_dim=4,
        dropout=0.0, use_predictor_head=False, token_channels=8,
    ).eval()
    tokens = torch.randn(2, 6, 16)
    mask = torch.tensor([[True] * 6, [True] * 6])
    cls = torch.randn(2, 8)
    full = salad.forward_sparse(tokens, mask, cls)
    padded = torch.cat([tokens, torch.randn(2, 3, 16)], dim=1)
    padded_mask = torch.cat([mask, torch.zeros(2, 3, dtype=torch.bool)], dim=1)
    padded_out = salad.forward_sparse(padded, padded_mask, cls)
    assert torch.allclose(full, padded_out, atol=1e-5)
    assert torch.allclose(full.norm(dim=-1), torch.ones(2), atol=1e-5)


def test_joint_permutation_invariance_in_eval_mode():
    torch.manual_seed(1)
    salad = SALAD(
        num_channels=8, num_clusters=2, cluster_dim=4, token_dim=3,
        dropout=0.0, use_predictor_head=False,
    ).eval()
    tokens = torch.randn(1, 5, 8)
    mask = torch.ones(1, 5, dtype=torch.bool)
    cls = torch.randn(1, 8)
    base = salad.forward_sparse(tokens, mask, cls)
    perm = torch.tensor([2, 0, 4, 1, 3])
    shuffled = salad.forward_sparse(tokens[:, perm], mask[:, perm], cls)
    assert torch.allclose(base, shuffled, atol=1e-5)


def test_dense_salad_forward_still_uses_the_patch_grid():
    torch.manual_seed(1)
    salad = SALAD(
        num_channels=8, num_clusters=2, cluster_dim=4, token_dim=3,
        dropout=0.0, use_predictor_head=False,
    ).eval()
    feats = torch.randn(2, 8, 3, 3)
    cls = torch.randn(2, 8)
    out = salad((feats, cls))
    assert out.shape == (2, 2 * 4 + 3)
    assert torch.allclose(out.norm(dim=-1), torch.ones(2), atol=1e-5)


def test_masked_assignment_rejects_short_token_sets():
    scores = torch.randn(1, 4, 3)
    mask = torch.tensor([[True, True, False]])
    try:
        masked_assignment(scores, mask, torch.tensor(1.0), num_clusters=4)
        raised = False
    except ValueError:
        raised = True
    assert raised


def test_uniform_keypoints_stay_inside_border():
    mask = torch.tensor([[True, True, False, True]])
    xy = uniform_keypoints(mask, (32, 32), border=4)
    valid = xy[0, mask[0]]
    assert torch.all(valid[:, 0] >= 4) and torch.all(valid[:, 0] < 28)
    assert torch.count_nonzero(xy[0, 2]) == 0


def test_frontend_stays_frozen():
    frontend = SuperPointFrontend(
        load_weights=False,
        detector=_FakeDetector(
            torch.zeros(1, 6, 2),
            F.normalize(torch.randn(1, 6, 256), dim=-1),
            torch.ones(1, 6, dtype=torch.bool),
        ),
    )
    frontend.train(True)
    keypoints, descriptors, mask, crop_hw = frontend.detect(torch.zeros(1, 3, 32, 32))
    assert crop_hw == (32, 32)
    assert all(not p.requires_grad for p in frontend.parameters())
    assert descriptors.shape[-1] == 256
    assert mask.all()
    assert keypoints.shape[-1] == 2
    assert torch.allclose(l2_rows(descriptors)[0].norm(dim=-1), torch.ones(6), atol=1e-4)
