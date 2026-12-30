"""P1 matrix, CLS-only path, freezing, and baseline parity."""
import pytest
import torch
import torch.nn.functional as F

from evalkit import cls_gem_parity
from evalkit.cls_gem_parity import CheckError, check_parity
from evalkit.dataset_list import KNOWN_DATASETS
from models import official_salad
from models.aggregators.gem import MaskedGeM
from models.cls_gem import ClsGeM
from models.cls_gem_runs import CAPS, DATASETS, REUSABLE, RUNS, Run, launch_order
from models.cls_gem_tokens import append_cls, pool_descriptor
from tests.cls_gem_helpers import SignedDino, build, detector
from tests.gem_helpers import blocky_images


def test_matrix_has_fifteen_runs_and_twelve_datasets():
    """Every sampled family covers every cap, and reused runs go last."""
    assert len(RUNS) == len({run.name for run in RUNS}) == 15
    for trial in ("T2", "T2_cls", "P1.2"):
        assert tuple(run.cap for run in RUNS if run.trial == trial) == CAPS
    assert {run.dim for run in RUNS if run.trial.endswith("_cls")} == {1536}
    assert {run.dim for run in RUNS if not run.trial.endswith("_cls")} == {768}
    assert len(set(DATASETS)) == 12 and set(DATASETS) <= set(KNOWN_DATASETS)
    assert "baidu" in DATASETS and "baidu_original" not in DATASETS
    assert launch_order()[-3:] == REUSABLE and len(launch_order()) == 15


@pytest.mark.parametrize("run", RUNS, ids=lambda run: run.name)
def test_outputs_are_unit_length_frozen_and_in_eval_mode(run):
    """Each run gives unit descriptors and stays frozen in eval mode."""
    model = build(run.name).train()
    out = model(blocky_images(2))
    assert out.shape == (2, run.dim)
    assert torch.allclose(out.norm(dim=-1), torch.ones(2), atol=1e-5)
    assert not any(param.requires_grad for param in model.parameters())
    assert not any(module.training for module in model.modules())
    assert (model.superpoint is not None) == run.sampled


def test_cls_only_is_normalized_cls_without_superpoint_or_gem():
    """P1.1 ignores patch features and needs no detector."""
    images = blocky_images(2)
    run = next(run for run in RUNS if run.trial == "P1.1")
    model = ClsGeM(run, SignedDino(), None)
    assert model.superpoint is None and model.gem is None
    expected = F.normalize(SignedDino()(images)[1], dim=-1)
    assert torch.allclose(model(images), expected, atol=1e-6)
    assert torch.equal(build("P1_1", SignedDino(50.0))(images), model(images))


def test_baselines_match_references_on_identical_weights(monkeypatch):
    """T1, T2, T1_cls and T2_cls equal the existing models."""
    def forbidden(*_args, **_kwargs):
        raise AssertionError("SALAD weights must not be loaded")

    monkeypatch.setattr(official_salad, "load_prefixed_weights", forbidden)
    monkeypatch.setattr(torch, "load", forbidden)
    checked = check_parity(SignedDino(), detector((300, 40)), blocky_images(2))
    expected = ["T1", "T2_k256", "T2_k1536", "T1_cls"]
    assert checked == expected + [f"T2_k{cap}_cls" for cap in CAPS]


def test_parity_check_rejects_a_different_backbone(monkeypatch):
    """A reference built on another backbone fails the check."""
    original = cls_gem_parity.reference_model
    monkeypatch.setattr(
        cls_gem_parity, "reference_model",
        lambda run, _dino, sp: original(run, SignedDino(), sp),
    )
    with pytest.raises(CheckError, match="backbones differ"):
        check_parity(SignedDino(), detector(), blocky_images(1))


def test_invalid_setups_fail_loudly():
    """Unknown runs and a missing detector are rejected."""
    with pytest.raises(ValueError, match="Unknown run"):
        ClsGeM(Run("T2", "none", 512), SignedDino(), detector())
    with pytest.raises(ValueError, match="needs SuperPoint"):
        ClsGeM(RUNS[1], SignedDino(), None)
    rows, cls = torch.ones(2, 3, 4), torch.ones(2, 4)
    mask = torch.ones(2, 3, dtype=torch.bool)
    with pytest.raises(ValueError, match="Bad rows"):
        append_cls(rows, mask[:, :2], cls)
    with pytest.raises(ValueError, match="does not fit"):
        append_cls(rows, mask, cls[:, :3])
    with pytest.raises(ValueError, match="Unknown pooling mode"):
        pool_descriptor("other", MaskedGeM(), rows, mask, cls)


def test_counts_are_recorded_before_the_cap_and_cleared():
    """Recorded counts exclude CLS and ignore the cap."""
    model = build("P1_2_k64", superpoint=detector((300, 0)))
    model(blocky_images(2))
    assert model.pop_counts().tolist() == [300, 0]
    assert model.pop_counts().numel() == 0
