"""F2, F3, F5 and V4: gradient scope, optimizer contents, overfit, reseeding."""
import pytest
import torch
import wandb

from models.gem_tokens import build_gem_tokens
from tests.gem_helpers import CONFIGS, blocky_images, gem_model

LABELS = torch.tensor([0, 0, 1, 1])
COUNTS = {"G1": 590593, "G2": 590593, "G3": 787201, "G4": 197377, "G5": 590593}


def _clone_encoder(model):
    """Return a copy of every frozen encoder weight."""
    copies = {}
    for name in ("backbone", "superpoint"):
        module = getattr(model, name)
        if module is not None:
            copies[name] = {k: v.detach().cpu().clone() for k, v in module.state_dict().items()}
    return copies


@pytest.mark.parametrize("experiment", ["G2", "G4"])
def test_f2_one_step_updates_only_the_head(experiment):
    model = gem_model(experiment)
    model.train()
    before = _clone_encoder(model)
    weight = model.projection.linear.weight.detach().clone()
    exponent = model.gem.p.detach().clone()
    opt = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=1e-2)
    loss, _ = model._vpr_loss(model(blocky_images(4)), LABELS)
    loss.backward()
    assert torch.isfinite(model.projection.linear.weight.grad).all()
    assert model.gem.p.grad is not None and torch.isfinite(model.gem.p.grad)
    opt.step()
    after = _clone_encoder(model)
    for name, tensors in before.items():
        assert all(torch.equal(tensors[k], after[name][k]) for k in tensors)
    assert not torch.equal(weight, model.projection.linear.weight)
    assert not torch.equal(exponent, model.gem.p)


@pytest.mark.parametrize("experiment", sorted(COUNTS))
def test_f3_optimizer_holds_only_the_linear_layer_and_p(experiment):
    model = gem_model(experiment)
    optimizer = model.configure_optimizers()[0][0]
    held = {id(p) for group in optimizer.param_groups for p in group["params"]}
    expected = {id(model.projection.linear.weight), id(model.projection.linear.bias), id(model.gem.p)}
    assert held == expected
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) == COUNTS[experiment]


def test_f5_head_overfits_cached_rows():
    model = gem_model("G2")
    images = blocky_images(8)
    labels = torch.tensor([0, 0, 1, 1, 2, 2, 3, 3])
    with torch.no_grad():
        patch = model.backbone(images)[0]
        tokens, mask = build_gem_tokens(model, images, patch)
    opt = torch.optim.AdamW(list(model.projection.parameters()) + [model.gem.p], lr=1e-3)
    losses = []
    for _ in range(40):
        desc = torch.nn.functional.normalize(model.gem(model.projection(tokens), mask), dim=-1)
        loss, _ = model._vpr_loss(desc, labels)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(float(loss.detach()))
    assert losses[-1] < 0.5 * losses[0]


def test_v4_on_fit_start_makes_the_next_draw_equal_for_every_variant():
    wandb.init(mode="disabled")
    draws = []
    for experiment in sorted(CONFIGS):
        model = gem_model(experiment)
        model.on_fit_start()
        draws.append(torch.rand(8))
    wandb.finish()
    assert all(torch.equal(draws[0], draw) for draw in draws[1:])
