"""Tests for masked GeM pooling and G1-G5 token selection."""
import pytest
import torch

from models.aggregators.gem import MaskedGeM
from models.gem_tokens import GEM_INPUT_DIMS, build_gem_tokens
from models.superpoint import SuperPointFrontend


def _fake_detector(gray):
    """Return 6 slots per image with 4 and 2 valid keypoints."""
    torch.manual_seed(1)
    keypoints = torch.randint(4, 60, (2, 6, 2)).float()
    mask = torch.tensor([[True] * 4 + [False] * 2, [True] * 2 + [False] * 4])
    return keypoints * mask[..., None], torch.randn(2, 6, 256) * mask[..., None], mask


def _tokens(experiment, training=False):
    torch.manual_seed(0)
    images, patch = torch.randn(2, 3, 70, 70), torch.randn(2, 768, 5, 5)
    frontend = SuperPointFrontend(load_weights=False, detector=_fake_detector)
    return build_gem_tokens(experiment, images, patch, frontend, training)


def test_gem_matches_hand_calculation():
    tokens = torch.tensor([[[1.0, -5.0], [2.0, 3.0]]])
    out = MaskedGeM(p_init=3.0)(tokens, torch.ones(1, 2, dtype=torch.bool))
    expected = torch.tensor([[(9 / 2) ** (1 / 3), (27 / 2) ** (1 / 3)]])
    assert torch.allclose(out, expected, atol=1e-5)


def test_gem_with_p_one_is_the_mean():
    tokens = torch.rand(3, 7, 4) + 0.1
    out = MaskedGeM(p_init=1.0)(tokens, torch.ones(3, 7, dtype=torch.bool))
    assert torch.allclose(out, tokens.mean(dim=1), atol=1e-5)


def test_padded_slots_do_not_change_the_result():
    gem, tokens = MaskedGeM(), torch.rand(2, 5, 4)
    padded = torch.cat([tokens, torch.full((2, 3, 4), 99.0)], dim=1)
    mask = torch.arange(8).expand(2, 8) < 5
    full = torch.ones(2, 5, dtype=torch.bool)
    assert torch.allclose(gem(padded, mask), gem(tokens, full), atol=1e-6)


def test_no_valid_tokens_keeps_output_and_gradients_finite():
    gem = MaskedGeM()
    tokens = torch.randn(2, 5, 4, requires_grad=True)
    mask = torch.tensor([[False] * 5, [True] * 5])
    gem(tokens, mask).sum().backward()
    assert torch.isfinite(gem(tokens, mask)).all()
    assert torch.isfinite(tokens.grad).all() and torch.isfinite(gem.p.grad)


def test_gem_ignores_fp16_autocast():
    tokens, mask = torch.rand(1, 6, 4) * 1e-2, torch.ones(1, 6, dtype=torch.bool)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out = MaskedGeM()(tokens, mask)
    assert out.dtype == torch.float32
    assert torch.allclose(out, MaskedGeM()(tokens, mask))


@pytest.mark.parametrize("experiment", sorted(GEM_INPUT_DIMS))
def test_token_width_mask_and_zeroed_padding(experiment):
    tokens, mask = _tokens(experiment)
    assert tokens.shape[-1] == GEM_INPUT_DIMS[experiment]
    expected = [25, 25] if experiment == "G1" else [4, 2]
    assert mask.sum(dim=1).tolist() == expected
    assert not tokens[~mask].any()


def test_g2_and_g3_share_dino_values_and_g3_g4_share_local_values():
    (g2, _), (g3, _), (g4, _) = _tokens("G2"), _tokens("G3"), _tokens("G4")
    assert torch.equal(g3[..., :768], g2)
    assert torch.equal(g3[..., 768:], g4)


def test_g5_is_repeatable_in_eval_and_random_in_training():
    assert torch.equal(_tokens("G5")[0], _tokens("G5")[0])
    assert not torch.equal(_tokens("G5")[0], _tokens("G2")[0])
    images, patch = torch.randn(2, 3, 70, 70), torch.randn(2, 768, 5, 5)
    frontend = SuperPointFrontend(load_weights=False, detector=lambda _: (
        torch.zeros(2, 6, 2), torch.zeros(2, 6, 256), torch.ones(2, 6).bool()))
    draws = [build_gem_tokens("G5", images, patch, frontend, True)[0] for _ in "ab"]
    assert not torch.equal(*draws)


def test_unknown_experiment_is_rejected():
    with pytest.raises(ValueError):
        build_gem_tokens("G9", torch.zeros(1, 3, 14, 14), None, None, False)
