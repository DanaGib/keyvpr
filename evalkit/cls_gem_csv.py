"""Incremental results CSV for the P1 CLS study."""
import csv
import os
from pathlib import Path
from typing import Dict, Optional, Tuple

from evalkit.results import save_results_csv
from models.cls_gem_runs import DATASETS, RUNS, Run

RECALLS = ("R@1", "R@5", "R@10", "R@20")
KEYPOINT_COLUMNS = ("mean_keypoints", "mean_keypoints_db", "mean_keypoints_query")
COLUMNS = (
    "run", "trial", "dataset", "dim", "max_keypoints", *KEYPOINT_COLUMNS,
    *RECALLS, "runtime_s", "encode_ms_per_image", "source",
)
Key = Tuple[str, str]  # run name, dataset


def load_rows(path: Path) -> Dict[Key, Dict]:
    """Read completed rows, or return an empty mapping on the first run."""
    if not Path(path).exists():
        return {}
    with open(path, newline="") as handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames or ()) != COLUMNS:
            raise ValueError(f"{path} has unexpected columns: {reader.fieldnames}")
        return {(row["run"], row["dataset"]): row for row in reader}


def save_rows(rows: Dict[Key, Dict], path: Path) -> None:
    """Replace the CSV atomically, grouped by dataset in matrix order."""
    order = [run.name for run in RUNS]
    keys = sorted(rows, key=lambda k: (DATASETS.index(k[1]), order.index(k[0])))
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    save_results_csv([rows[key] for key in keys], path.stem, temporary)
    os.replace(temporary, path)


def make_row(
    run: Run,
    dataset: str,
    recalls: Dict,
    keypoints: Dict[str, str],
    runtime_s: Optional[float],
    encode_ms: float,
    source: str,
) -> Dict:
    """Build one CSV row. Missing values are written as empty cells."""
    row = dict.fromkeys(COLUMNS, "")
    row.update({
        "run": run.name,
        "trial": run.trial,
        "dataset": dataset,
        "dim": run.dim,
        "max_keypoints": "" if run.cap is None else run.cap,
        "runtime_s": "" if runtime_s is None else f"{runtime_s:.1f}",
        "encode_ms_per_image": f"{encode_ms:.3f}",
        "source": source,
    })
    row.update(keypoints)
    row.update({name: recalls[name] for name in RECALLS})
    return row
