"""Descriptor extraction that keeps keypoint counts and timing with the cache."""
import time
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch

from evalkit.cls_gem_reuse import DB_FILE, QUERY_FILE, cache_fits
from evalkit.cls_gem_stats import STATS_FILE, read_json, write_json
from utils.extraction import _db_cache_key, extract_descriptors

# Shared databases of one run: key -> (descriptors, uncapped counts or None).
SharedDbs = Dict[tuple, Tuple[np.ndarray, Optional[np.ndarray]]]


def _load_saved(cache_dir: Path, dataset, dim: int):
    """Return saved stats when both descriptors and stats are complete."""
    stats = read_json(cache_dir / STATS_FILE)
    if stats is None or not cache_fits(cache_dir, dataset, dim):
        return None
    return stats


def seed_shared_db(cache_dir: Path, dataset, dim: int, shared: SharedDbs) -> None:
    """Offer a finished dataset's database to later datasets after a resume."""
    key = _db_cache_key(dataset)
    stats = None if key in shared else _load_saved(cache_dir, dataset, dim)
    if stats is not None:
        counts = stats["db_counts"]
        shared[key] = (
            np.load(cache_dir / DB_FILE),
            None if counts is None else np.asarray(counts),
        )


def _split_counts(model, dataset, reused):
    """Split recorded counts into database and query parts."""
    if not model.run.sampled:
        return None, None
    counts = model.pop_counts().numpy()
    if reused is not None:
        counts = np.concatenate([reused[1], counts])
    total = dataset.num_references + dataset.num_queries
    if len(counts) != total:
        raise RuntimeError(f"Recorded {len(counts)} keypoint counts for {total} images")
    return counts[: dataset.num_references], counts[dataset.num_references :]


def extract_with_stats(
    model, dataset, args, cache_dir: Path, shared: SharedDbs, device: torch.device
) -> Dict:
    """Make sure ``cache_dir`` holds descriptors and return their stats.

    Returns:
        ``extract_s``, ``db_counts`` and ``query_counts``. Counts are None
        for runs without SuperPoint.
    """
    cache_dir, key = Path(cache_dir), _db_cache_key(dataset)
    stats = _load_saved(cache_dir, dataset, model.run.dim)
    if stats is not None:
        seed_shared_db(cache_dir, dataset, model.run.dim, shared)
        return stats
    for name in (STATS_FILE, DB_FILE, QUERY_FILE):
        (cache_dir / name).unlink(missing_ok=True)
    reused = shared.get(key)
    model.pop_counts()
    start = time.perf_counter()
    db_cache = {} if reused is None else {key: reused[0]}
    db_desc = extract_descriptors(model, device, dataset, args, cache_dir, db_cache)[0]
    elapsed = time.perf_counter() - start
    db_counts, query_counts = _split_counts(model, dataset, reused)
    shared[key] = (db_desc, db_counts)
    stats = {
        "extract_s": elapsed,
        "db_counts": None if db_counts is None else db_counts.tolist(),
        "query_counts": None if query_counts is None else query_counts.tolist(),
    }
    write_json(cache_dir / STATS_FILE, stats)
    return stats
