"""Keypoint counts and timing stored beside the P1 descriptor caches."""
import json
import os
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np

from evalkit.cls_gem_csv import KEYPOINT_COLUMNS

Counts = Tuple[np.ndarray, np.ndarray]  # per-image counts: database, queries
STATS_FILE = "stats.json"


def _replace(path: Path, write) -> None:
    """Write through a temporary file so an interrupt leaves no partial file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with open(temporary, "wb") as handle:
        write(handle)
    os.replace(temporary, path)


def write_json(path: Path, data: Dict) -> None:
    """Save a small dictionary atomically."""
    _replace(Path(path), lambda handle: handle.write(json.dumps(data).encode()))


def read_json(path: Path) -> Optional[Dict]:
    """Load a saved dictionary, or return None if missing or corrupt."""
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None


def counts_path(cache_root: Path, dataset_name: str) -> Path:
    """Return where the uncapped counts of one dataset are stored."""
    return Path(cache_root) / "keypoint_counts" / f"{dataset_name}.npz"


def save_counts(cache_root: Path, dataset_name: str, counts: Counts) -> None:
    """Save per-image counts taken before any keypoint cap."""
    db, query = counts
    _replace(
        counts_path(cache_root, dataset_name),
        lambda handle: np.savez(handle, db=db, query=query),
    )


def load_counts(cache_root: Path, dataset_name: str, dataset) -> Optional[Counts]:
    """Load saved counts when their lengths match the dataset."""
    try:
        with np.load(counts_path(cache_root, dataset_name)) as data:
            db, query = data["db"], data["query"]
    except (OSError, ValueError, KeyError, EOFError):
        return None
    if (len(db), len(query)) != (dataset.num_references, dataset.num_queries):
        return None
    return db, query


def keypoint_columns(counts: Optional[Counts], cap: Optional[int]) -> Dict[str, str]:
    """Return mean valid keypoints after the cap, excluding CLS.

    Slots are sorted by score, so the count kept at ``cap`` is
    ``min(count, cap)``. Runs without SuperPoint get empty cells.
    """
    if counts is None or cap is None:
        return dict.fromkeys(KEYPOINT_COLUMNS, "")
    db, query = (np.minimum(part, cap) for part in counts)
    means = (np.concatenate([db, query]).mean(), db.mean(), query.mean())
    return {name: f"{mean:.2f}" for name, mean in zip(KEYPOINT_COLUMNS, means)}
