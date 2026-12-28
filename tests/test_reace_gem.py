"""ReACE-style GeM trials: feature rows, caps, descriptors and the single CSV."""
import csv
from types import SimpleNamespace

import pytest
import torch

import eval_reace_gem as script
from models.reace_gem import RUNS, ReaceGeM, Run
from models.superpoint_ops import sample_dino
from tests.gem_helpers import blocky_images, fake_frontend

TOP = 1536


class FakeDino(torch.nn.Module):
    """Return a fixed large-magnitude 5x5 patch map, like native DINOv2 rows."""

    def forward(self, images):
        gen = torch.Generator().manual_seed(0)
        patch = torch.randn(1, 768, 5, 5, generator=gen) * 5
        return patch.expand(len(images), -1, -1, -1), None


def _rows(run, frontend=None, images=None):
    images = blocky_images(2) if images is None else images
    model = ReaceGeM(run, FakeDino(), frontend or fake_frontend())
    patch = model.dino(images)[0]
    return (*model.select_rows(images, patch), patch, images)


@pytest.mark.parametrize("run", RUNS, ids=lambda run: run.name)
def test_descriptors_are_unit_length_and_nothing_is_trainable(run):
    model = ReaceGeM(run, FakeDino(), fake_frontend())
    out = model(blocky_images(2))
    assert out.shape == (2, 1024 if run.trial == "T3" else 768)
    assert torch.allclose(out.norm(dim=-1), torch.ones(2), atol=1e-5)
    assert float(model.gem.p) == 3.0 and not any(p.requires_grad for p in model.parameters())


def test_dino_rows_keep_their_native_scale():
    dense, _, patch, _ = _rows(Run("T1"))
    assert torch.equal(dense, patch.flatten(2).transpose(1, 2))
    rows, mask, patch, images = _rows(Run("T2", TOP))
    points = fake_frontend().detect(images)[0]
    assert torch.equal(rows[mask], sample_dino(patch, points, 70, 70)[mask])


def test_t3_appends_superpoint_times_16_to_the_t2_rows():
    t2, mask, _, images = _rows(Run("T2", TOP))
    t3, _, _, _ = _rows(Run("T3", TOP))
    descriptors = fake_frontend().detect(images)[1]
    assert torch.equal(t3, torch.cat([t2, descriptors * mask[..., None] * 16], dim=-1))


@pytest.mark.parametrize("trial", ["T2", "T4"])
def test_smaller_caps_are_prefixes_with_matched_counts(trial):
    full, full_mask, _, _ = _rows(Run(trial, TOP), fake_frontend((600, 100), 600))
    rows, mask, _, _ = _rows(Run(trial, 256), fake_frontend((600, 100), 600))
    assert mask.sum(dim=1).tolist() == [256, 100]
    assert torch.equal(rows, full[:, :256]) and full_mask.sum() == 700


def test_t4_points_repeat_and_do_not_depend_on_the_batch():
    both = _rows(Run("T4", TOP))[0]
    alone = _rows(Run("T4", TOP), images=blocky_images(2)[:1])[0]
    assert torch.allclose(both[0], alone[0], atol=1e-5)
    assert not torch.allclose(both, _rows(Run("T2", TOP))[0])


def test_image_without_keypoints_gives_a_finite_unit_vector():
    out = ReaceGeM(Run("T3", TOP), FakeDino(), fake_frontend((0, 3)))(blocky_images(2))
    assert torch.isfinite(out).all()
    assert torch.allclose(out.norm(dim=-1), torch.ones(2), atol=1e-5)
    with pytest.raises(ValueError, match="Unknown run"):
        ReaceGeM(Run("T3", 256), FakeDino(), fake_frontend())


def test_script_writes_one_csv_and_survives_a_failed_dataset(tmp_path, monkeypatch):
    assert not {"pitts30k_val", "MSLS_Test"} & set(script.DATASETS)

    def fake_evaluate(model, dataset, name, args, cache_dir, db_cache, device):
        if name == "SPED":
            raise FileNotFoundError("missing dataset")
        return [{key: 50.0 for key in script.RECALLS}], db_cache

    path = tmp_path / "reace_gem.csv"
    monkeypatch.setattr(script, "CSV_PATH", path)
    monkeypatch.setattr(script, "build_encoders", lambda: (FakeDino(), fake_frontend()))
    monkeypatch.setattr(script, "get_val_dataset", lambda *_: (None,))
    monkeypatch.setattr(script, "evaluate_global", fake_evaluate)
    for trials, datasets, code in ((["T1", "T2"], ["MSLS", "SPED"], 1), (["T3"], ["MSLS"], 0)):
        args = SimpleNamespace(trials=trials, datasets=datasets, device="cpu")
        monkeypatch.setattr(script, "parse_args", lambda args=args: args)
        assert script.main() == code
    rows = list(csv.DictReader(open(path)))
    assert [(r["trial"], r["max_keypoints"]) for r in rows] == [
        ("T1", ""), ("T2", "256"), ("T2", "512"), ("T2", "1536"), ("T3", "1536")]
    assert list(rows[0]) == ["trial", "max_keypoints", "dataset", *script.RECALLS]
    assert [p.name for p in tmp_path.iterdir()] == ["reace_gem.csv"]
