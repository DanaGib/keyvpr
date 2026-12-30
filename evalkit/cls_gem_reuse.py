"""Read-only access to earlier results on the original Hub backbone."""
import csv
import math
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np

from evalkit.cls_gem_csv import RECALLS
from models.cls_gem_runs import REUSABLE, Run

OLD_CSV = Path("results/eval/reace_gem.csv")
OLD_CACHE = Path("results/desc_cache_reace_gem")
SOURCE = "reace_gem"
DB_FILE, QUERY_FILE = "database_descriptors.npy", "queries_descriptors.npy"


def cache_shapes(cache_dir: Path) -> Optional[Tuple[Tuple[int, ...], ...]]:
    """Return the database and query array shapes, or None if unreadable."""
    try:
        return tuple(
            np.load(Path(cache_dir) / name, mmap_mode="r").shape
            for name in (DB_FILE, QUERY_FILE)
        )
    except (OSError, ValueError, EOFError):
        return None


def cache_fits(cache_dir: Path, dataset, dim: int) -> bool:
    """Return True when cached arrays match the dataset sizes and width."""
    expected = ((dataset.num_references, dim), (dataset.num_queries, dim))
    return cache_shapes(cache_dir) == expected


def _valid_recalls(row: Dict) -> bool:
    """Accept finite percentages that never decrease as k grows."""
    try:
        values = [float(row[name]) for name in RECALLS]
    except (KeyError, TypeError, ValueError):
        return False
    in_range = all(math.isfinite(v) and 0.0 <= v <= 100.0 for v in values)
    return in_range and values == sorted(values)


def find_reusable(
    run: Run,
    dataset_name: str,
    dataset,
    csv_path: Path = OLD_CSV,
    cache_root: Path = OLD_CACHE,
) -> Optional[Dict[str, str]]:
    """Return earlier recalls for an identical configuration.

    Args:
        run: Requested configuration.
        dataset_name: Dataset key.
        dataset: Loaded dataset, used to check the old cache sizes.
        csv_path: Results of ``eval_reace_gem.py``.
        cache_root: Descriptor cache of that evaluation.

    Returns:
        Recall strings, or None when the row must be evaluated fresh.
    """
    if run.name not in REUSABLE or not Path(csv_path).exists():
        return None
    wanted = (run.trial, str(run.cap or ""), dataset_name)
    with open(csv_path, newline="") as handle:
        matches = [
            row for row in csv.DictReader(handle)
            if (row.get("trial"), row.get("max_keypoints"), row.get("dataset"))
            == wanted
        ]
    if len(matches) != 1 or not _valid_recalls(matches[0]):
        return None
    # The old cache proves the row was computed on a dataset of this size.
    if not cache_fits(Path(cache_root) / run.name / dataset_name, dataset, run.dim):
        return None
    return {name: matches[0][name] for name in RECALLS}
