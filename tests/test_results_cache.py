"""Recall CSV columns and descriptor-cache reuse."""
import csv

import numpy as np

from evalkit.results import RECALL_COLUMNS, save_results_csv
from utils.extraction import _db_cache_key, _try_load_from_disk


def test_recall_csv_columns(tmp_path):
    """One run writes model, dataset, and R@1 through R@20."""
    row = {"model": "selavpr", "dataset": "SPED", "R@1": 1.0, "R@5": 2.0, "R@10": 3.0, "R@20": 4.0}
    path = save_results_csv([row], "run", tmp_path / "recalls.csv")
    with open(path, newline="") as handle:
        saved = list(csv.DictReader(handle))
    assert list(saved[0]) == RECALL_COLUMNS
    assert saved[0]["model"] == "selavpr"
    assert saved[0]["R@20"] == "4.0"


class _Dataset:
    """Stand-in exposing only the sizes the cache check reads."""

    def __init__(self, num_references, num_queries):
        self.num_references = num_references
        self.num_queries = num_queries


def test_descriptor_cache_hit_and_size_mismatch(tmp_path):
    """A cache hit returns both arrays. A length mismatch forces a miss."""
    dataset = _Dataset(2, 1)
    assert _try_load_from_disk(tmp_path, dataset) is None
    np.save(tmp_path / "database_descriptors.npy", np.zeros((2, 4), dtype=np.float32))
    np.save(tmp_path / "queries_descriptors.npy", np.ones((1, 4), dtype=np.float32))
    db_desc, q_desc, stacked = _try_load_from_disk(tmp_path, dataset)
    assert db_desc.shape == (2, 4)
    assert q_desc.shape == (1, 4)
    assert stacked.shape == (3, 4)
    assert _try_load_from_disk(tmp_path, _Dataset(2, 9)) is None


def test_db_cache_key_separates_equal_sized_databases():
    """pitts30k splits can share a DB length without sharing descriptors."""
    left = _Dataset(2, 1)
    right = _Dataset(2, 1)
    left.dbImages = ["val/database/a.jpg", "val/database/b.jpg"]
    right.dbImages = ["test/database/a.jpg", "test/database/b.jpg"]
    assert _db_cache_key(left) != _db_cache_key(right)
    twin = _Dataset(2, 3)
    twin.dbImages = list(left.dbImages)
    assert _db_cache_key(left) == _db_cache_key(twin)
