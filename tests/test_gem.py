"""M1-M5: masked GeM pooling."""
import pytest
import torch

from models.aggregators.gem import MaskedGeM


def test_m1_hand_values():
    gem = MaskedGeM(p_init=3.0)
    out = gem(torch.tensor([[[1.0], [2.0], [3.0]]]), torch.ones(1, 3, dtype=torch.bool))
    assert out[0, 0].item() == pytest.approx(12 ** (1 / 3), abs=1e-5)
    tokens = torch.rand(3, 7, 4) + 0.1
    mean = MaskedGeM(p_init=1.0)(tokens, torch.ones(3, 7, dtype=torch.bool))
    assert torch.allclose(mean, tokens.mean(dim=1), atol=1e-5)


def test_m1_exponent_is_bounded():
    tokens, mask = torch.rand(1, 4, 3) + 0.5, torch.ones(1, 4, dtype=torch.bool)
    wild, capped = MaskedGeM(p_init=50.0), MaskedGeM(p_init=6.0)
    assert torch.allclose(wild(tokens, mask), capped(tokens, mask))


@pytest.mark.parametrize("valid", [0, 1, 32])
def test_m2_padding_never_leaks(valid):
    gem = MaskedGeM()
    gem.projection_bias = 0.3
    tokens = torch.rand(1, 40, 5) + gem.projection_bias
    mask = torch.arange(40)[None] < valid
    padded = torch.cat([tokens[:, :valid], torch.full((1, 40 - valid, 5), 99.0)], dim=1)
    reference = tokens[:, :valid] if valid else torch.full((1, 1, 5), 1e-6)
    ref_mask = torch.ones(1, max(valid, 1), dtype=torch.bool)
    assert torch.allclose(gem(padded, mask), gem(reference, ref_mask), atol=1e-6)


def test_m3_row_order_does_not_matter():
    tokens, mask = torch.randn(2, 9, 4), torch.rand(2, 9) > 0.3
    order = torch.randperm(9)
    gem = MaskedGeM()
    assert torch.allclose(gem(tokens, mask), gem(tokens[:, order], mask[:, order]), atol=1e-6)


def test_m4_empty_image_is_finite_even_at_p_six():
    gem = MaskedGeM(p_init=6.0)
    tokens = torch.randn(2, 5, 4, requires_grad=True)
    mask = torch.tensor([[False] * 5, [True] * 5])
    out = gem(tokens, mask)
    out.sum().backward()
    assert torch.isfinite(out).all() and torch.isfinite(tokens.grad).all()
    assert torch.isfinite(gem.p.grad)


def test_m5_pooling_stays_float32_under_autocast():
    tokens, mask = torch.rand(1, 6, 4) * 1e-2, torch.ones(1, 6, dtype=torch.bool)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out = MaskedGeM()(tokens, mask)
    assert out.dtype == torch.float32 and torch.allclose(out, MaskedGeM()(tokens, mask))
