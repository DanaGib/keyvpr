"""S1-S4: DINOv2 sampling geometry, crop handling and optional ReACE parity."""
import os
import sys

import pytest
import torch
import torch.nn.functional as F

from models.superpoint_ops import pixel_index_to_patch_coord, sample_dino


def _ramp(height, width, channels=3):
    """Return a map whose channels hold the column, the row and their sum."""
    rows = torch.arange(height).float().view(1, 1, height, 1).expand(1, 1, height, width)
    cols = torch.arange(width).float().view(1, 1, 1, width).expand(1, 1, height, width)
    return torch.cat([cols, rows, cols + rows][:channels], dim=1)


def _sampled_patch_coord(pixel, size, patches):
    feat = _ramp(patches, patches, 2)
    out = sample_dino(feat, torch.tensor([[[float(pixel), float(pixel)]]]), size, size)
    return out[0, 0].tolist()


def test_s1_pixel_center_maps_to_expected_patch_coordinate():
    assert pixel_index_to_patch_coord(80) == pytest.approx(5.25)
    assert pixel_index_to_patch_coord(122) == pytest.approx(8.25)
    # (5.25, 8.25) blends columns 5-6 and rows 8-9 with weights .5625/.1875/.1875/.0625.
    feat = torch.zeros(1, 1, 16, 16)
    feat[0, 0, 8, 5], feat[0, 0, 8, 6], feat[0, 0, 9, 5], feat[0, 0, 9, 6] = 1, 2, 3, 4
    out = sample_dino(feat, torch.tensor([[[80.0, 122.0]]]), 224, 224)
    assert out[0, 0, 0] == pytest.approx(0.5625 + 0.375 + 0.5625 + 0.25)


@pytest.mark.parametrize("pixel,size", [(0, 224), (223, 224), (111, 224), (160, 322), (7, 70)])
def test_s1_edges_and_midpoints_follow_the_half_pixel_rule(pixel, size):
    patches = size // 14
    x, y = _sampled_patch_coord(pixel, size, patches)
    expected = min(max(pixel_index_to_patch_coord(pixel), 0.0), patches - 1.0)
    assert x == pytest.approx(expected, abs=1e-4) and y == pytest.approx(expected, abs=1e-4)


def test_s1_non_square_map_keeps_x_and_y_apart():
    out = sample_dino(_ramp(4, 6, 2), torch.tensor([[[70.0, 14.0]]]), 56, 84)
    assert out[0, 0].tolist() == pytest.approx([4.5357, 0.5357], abs=1e-3)


def test_s2_sampling_uses_the_full_image_not_the_superpoint_crop():
    feat = _ramp(23, 23, 2)
    point = torch.tensor([[[300.0, 300.0]]])
    full = sample_dino(feat, point, 322, 322)[0, 0]
    cropped = sample_dino(feat, point, 320, 320)[0, 0]
    expected = [min(max((300.5 / 322) * 23 - 0.5, 0), 22)] * 2
    assert full.tolist() == pytest.approx(expected, abs=1e-4)
    assert not torch.allclose(full, cropped, atol=1e-3)


def test_s3_matches_an_independent_sample_then_normalize():
    torch.manual_seed(0)
    feat = torch.randn(2, 8, 5, 7) * torch.tensor([1.0, 5, 0.2, 3, 1, 2, 4, 0.5]).view(1, 8, 1, 1)
    points = torch.rand(2, 9, 2) * torch.tensor([97.0, 69.0])
    grid = torch.stack([2 * (points[..., 0] + 0.5) / 98 - 1, 2 * (points[..., 1] + 0.5) / 70 - 1], -1)
    expected = F.grid_sample(feat, grid.unsqueeze(2), align_corners=False, padding_mode="border")
    expected = expected.squeeze(-1).transpose(1, 2)
    assert torch.allclose(sample_dino(feat, points, 70, 98), expected, atol=1e-5)


@pytest.mark.skipif(not os.environ.get("REACE_SRC"), reason="REACE_SRC not set")
def test_s4_matches_reace_samplers():
    sys.path.insert(0, os.environ["REACE_SRC"])
    reace = pytest.importorskip("reace.models.superpoint")
    torch.manual_seed(0)
    feat, desc = torch.randn(2, 16, 6, 6), torch.randn(2, 256, 8, 8)
    points = torch.randint(0, 64, (2, 20, 2)).float()
    ours = sample_dino(feat, points, 84, 84)
    theirs = reace.sample_streams_at_keypoints(points, feat, desc, (84, 84))
    assert torch.allclose(ours, theirs[0], atol=1e-5)
