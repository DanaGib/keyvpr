"""Resume, failure handling, CSV writing, and timing in the P1 evaluation."""
from types import SimpleNamespace

import pytest
import torch

import eval_cls_gem as script
from evalkit import cls_gem_measure
from evalkit.cls_gem_csv import COLUMNS, RECALLS, load_rows, make_row, save_rows
from evalkit.cls_gem_loop import evaluate_run
from models.cls_gem_runs import RUN_BY_NAME
from tests.cls_gem_eval_helpers import context, count_calls
from tests.cls_gem_helpers import TinyDataset, build


def _row(run, dataset):
    """Return a placeholder CSV row."""
    recalls = dict.fromkeys(RECALLS, 50.0)
    return make_row(RUN_BY_NAME[run], dataset, recalls, {}, 2.0, 1.0, "fresh")


def test_csv_is_ordered_and_rejects_foreign_columns(tmp_path):
    """Rows follow dataset and matrix order, and no temporary file remains."""
    path = tmp_path / "out.csv"
    keys = [("P1_1", "baidu"), ("P1_1", "MSLS"), ("T1", "MSLS")]
    save_rows({key: _row(*key) for key in keys}, path)
    assert list(load_rows(path)) == [keys[2], keys[1], keys[0]]
    assert tuple(load_rows(path)[keys[0]]) == COLUMNS
    assert [p.name for p in tmp_path.iterdir()] == ["out.csv"]
    path.write_text("trial,dataset\nT1,MSLS\n")
    with pytest.raises(ValueError, match="unexpected columns"):
        load_rows(path)


def test_failure_does_not_stop_the_run_and_resume_skips_done_rows(tmp_path):
    """Completed rows survive a failure and are not evaluated again."""
    path, names = tmp_path / "out.csv", ["MSLS", "MSLS_blur"]

    def flaky(name):
        if name == "MSLS_blur":
            raise FileNotFoundError("missing dataset")
        return TinyDataset()

    failed = evaluate_run(context(tmp_path, "T2_k64"), names, {}, path, flaky)
    assert failed == ["T2_k64/MSLS_blur"]
    rows = load_rows(path)
    assert list(rows) == [("T2_k64", "MSLS")]
    ctx = context(tmp_path, "T2_k64")
    calls = count_calls(ctx.model)
    assert evaluate_run(ctx, names, rows, path, lambda _: TinyDataset()) == []
    assert sum(calls) == 2  # Only the queries: the database came from disk.
    assert len(load_rows(path)) == 2


def test_latency_is_measured_once(tmp_path, monkeypatch):
    """A saved latency is reused on resume."""
    monkeypatch.setattr(cls_gem_measure, "time_encode", lambda *_: 2.5)
    model, cpu = build("T2_k64"), torch.device("cpu")
    assert cls_gem_measure.encode_latency(model, tmp_path, lambda: None, cpu) == 2.5
    assert cls_gem_measure.encode_latency(model, tmp_path, None, cpu) == 2.5


def test_entry_point_skips_completed_work(tmp_path, monkeypatch):
    """Nothing is loaded when every requested row exists."""
    path = tmp_path / "out.csv"
    save_rows({("T1", "MSLS"): _row("T1", "MSLS")}, path)
    args = SimpleNamespace(runs=["T1"], datasets=["MSLS"], device="cpu",
                           preflight=False)
    monkeypatch.setattr(script, "CSV_PATH", path)
    monkeypatch.setattr(script, "parse_args", lambda: args)
    monkeypatch.setattr(script, "build_encoders", lambda: pytest.fail("loaded"))
    assert script.main() == 0


def test_entry_point_returns_failure_code(tmp_path, monkeypatch):
    """A failed dataset makes the process exit with 1."""
    args = SimpleNamespace(runs=["P1_1"], datasets=["MSLS"], device="cpu",
                           preflight=False)

    def missing(name):
        raise FileNotFoundError(name)

    monkeypatch.setattr(script, "CSV_PATH", tmp_path / "out.csv")
    monkeypatch.setattr(script, "parse_args", lambda: args)
    monkeypatch.setattr(script, "build_encoders",
                        lambda: (torch.nn.Identity(), torch.nn.Identity()))
    monkeypatch.setattr(script, "build_context",
                        lambda *_: context(tmp_path, "P1_1"))
    monkeypatch.setattr(script, "load_dataset", missing)
    assert script.main() == 1
