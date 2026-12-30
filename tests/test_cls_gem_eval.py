"""Reuse, keypoint counts, and caching in the P1 evaluation."""
import numpy as np
import pytest

from evalkit.cls_gem_eval import evaluate_one
from evalkit.cls_gem_extract import seed_shared_db
from evalkit.cls_gem_stats import STATS_FILE, keypoint_columns, load_counts
from tests.cls_gem_eval_helpers import context, count_calls, write_old
from tests.cls_gem_helpers import TinyDataset


def test_fresh_row_reports_counts_runtime_and_latency(tmp_path):
    """A fresh sampled row fills every column."""
    data = TinyDataset()
    row = evaluate_one(context(tmp_path, "P1_2_k128"), data, "MSLS")
    db, query = load_counts(tmp_path / "cache", "MSLS", data)
    assert row["source"] == "fresh" and row["trial"] == "P1.2"
    assert row["dim"] == 768 and row["max_keypoints"] == 128
    assert row["mean_keypoints_db"] == f"{np.minimum(db, 128).mean():.2f}"
    assert row["mean_keypoints_query"] == f"{np.minimum(query, 128).mean():.2f}"
    assert float(row["runtime_s"]) >= 0 and row["encode_ms_per_image"] == "1.500"


def test_runs_without_keypoints_leave_counts_blank(tmp_path):
    """P1.1 has no cap and no keypoint means."""
    row = evaluate_one(context(tmp_path, "P1_1"), TinyDataset(), "MSLS")
    assert row["max_keypoints"] == "" and row["mean_keypoints"] == ""


def test_identical_result_is_reused_with_stored_counts(tmp_path):
    """A reused row keeps old recalls and derives counts from a fresh run."""
    data = TinyDataset()
    evaluate_one(context(tmp_path, "T2_k64"), data, "MSLS")
    write_old(tmp_path, "T2,256,MSLS,10.5,20,30,40")
    ctx = context(tmp_path, "T2_k256")
    ctx.superpoint = None  # Stored counts make the fallback pass unnecessary.
    calls = count_calls(ctx.model)
    row = evaluate_one(ctx, data, "MSLS")
    counts = load_counts(tmp_path / "cache", "MSLS", data)
    assert row["source"] == "reace_gem" and row["R@1"] == "10.5"
    assert row["runtime_s"] == "" and not calls
    assert row["mean_keypoints"] == keypoint_columns(counts, 256)["mean_keypoints"]


def test_missing_counts_come_from_a_superpoint_only_pass(tmp_path):
    """The fallback pass matches the counts recorded during extraction."""
    data = TinyDataset()
    write_old(tmp_path, "T2,256,MSLS,10,20,30,40")
    evaluate_one(context(tmp_path, "T2_k256"), data, "MSLS")
    fallback = load_counts(tmp_path / "cache", "MSLS", data)
    other = tmp_path / "other"
    evaluate_one(context(other, "T2_k64"), data, "MSLS")
    recorded = load_counts(other / "cache", "MSLS", data)
    assert all(np.array_equal(a, b) for a, b in zip(fallback, recorded))


@pytest.mark.parametrize("line,num_db", [
    ("T2,512,MSLS,10,20,30,40", 4),
    ("T2,256,MSLS,,20,30,40", 4),
    ("T2,256,MSLS,50,20,30,40", 4),
    ("T2,256,MSLS,10,20,30,40", 5),
])
def test_missing_or_invalid_old_rows_are_evaluated(tmp_path, line, num_db):
    """Absent rows, bad recalls, and stale caches fall back to a fresh run."""
    write_old(tmp_path, line, num_db=num_db)
    row = evaluate_one(context(tmp_path, "T2_k256"), TinyDataset(), "MSLS")
    assert row["source"] == "fresh"


def test_shared_database_keeps_its_counts_across_a_resume(tmp_path):
    """A shared database is encoded once, also after restarting."""
    first, second = TinyDataset(), TinyDataset(query_seed=7)
    evaluate_one(context(tmp_path, "T2_k128"), first, "MSLS")
    ctx = context(tmp_path, "T2_k128")
    seed_shared_db(ctx.cache_dir("MSLS"), first, 768, ctx.shared)
    calls = count_calls(ctx.model)
    row = evaluate_one(ctx, second, "MSLS_blur")
    assert sum(calls) == 2
    alone = evaluate_one(context(tmp_path / "alone", "T2_k128"), second, "MSLS_blur")
    assert row["mean_keypoints"] == alone["mean_keypoints"]
    assert row["mean_keypoints_query"] == alone["mean_keypoints_query"]


def test_cache_is_reused_only_with_its_stats(tmp_path):
    """Complete caches skip encoding. Caches without stats are recomputed."""
    data = TinyDataset()
    evaluate_one(context(tmp_path, "T2_k64"), data, "MSLS")
    ctx = context(tmp_path, "T2_k64")
    calls = count_calls(ctx.model)
    evaluate_one(ctx, data, "MSLS")
    assert not calls
    (ctx.cache_dir("MSLS") / STATS_FILE).unlink()
    evaluate_one(context(tmp_path, "T2_k64"), data, "MSLS")
    assert (ctx.cache_dir("MSLS") / STATS_FILE).exists()
