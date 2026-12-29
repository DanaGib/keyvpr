"""Frozen official eval: dataset exclusions, CSV resume, and failed datasets."""
import csv
from types import SimpleNamespace

import eval_frozen_official as script
from models.frozen_official_runs import RUNS
from tests.frozen_official_helpers import FakeDino, tiny_salad
from tests.gem_helpers import fake_frontend


def test_eval_excludes_unlabeled_and_pitts250k():
    assert "MSLS_Test" not in script.DATASETS
    assert "pitts250k_test" not in script.DATASETS
    assert "pitts30k_test" in script.DATASETS
    assert {run.name for run in RUNS} >= {
        "T1", "T2_k256", "T3_k256", "T3_k1536", "T1_cls", "salad_T1", "salad_T2_k256",
    }
    assert "CLS_only" not in {run.name for run in RUNS}


def test_script_writes_csv_skips_finished_rows_and_survives_failure(tmp_path, monkeypatch):
    def fake_evaluate(model, dataset, name, args, cache_dir, db_cache, device):
        if name == "SPED":
            raise FileNotFoundError("missing dataset")
        cache_dir.mkdir(parents=True, exist_ok=True)
        return [{key: 50.0 for key in script.RECALLS}], db_cache

    path = tmp_path / "frozen_official.csv"
    monkeypatch.setattr(script, "CSV_PATH", path)
    monkeypatch.setattr(script, "CACHE_ROOT", tmp_path / "cache")
    monkeypatch.setattr(
        script, "load_trial_encoders", lambda _need: (FakeDino(), fake_frontend(), tiny_salad())
    )
    monkeypatch.setattr(script, "get_val_dataset", lambda *_: (None,))
    monkeypatch.setattr(script, "evaluate_global", fake_evaluate)
    args = SimpleNamespace(runs=["T1", "salad_T1"], datasets=["MSLS", "SPED"], device="cpu")
    monkeypatch.setattr(script, "parse_args", lambda: args)
    assert script.main() == 1
    rows = list(csv.DictReader(open(path)))
    assert [(row["trial"], row["dataset"]) for row in rows] == [
        ("T1", "MSLS"), ("salad_T1", "MSLS")]
    calls = {"n": 0}

    def counted(*call_args, **kwargs):
        calls["n"] += 1
        return fake_evaluate(*call_args, **kwargs)

    monkeypatch.setattr(script, "evaluate_global", counted)
    args.datasets = ["MSLS"]
    assert script.main() == 0
    assert calls["n"] == 0
