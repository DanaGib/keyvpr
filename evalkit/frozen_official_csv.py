"""CSV helpers for the frozen official SALAD evaluation."""
import csv
from pathlib import Path
from typing import Dict, Iterable, Tuple

from evalkit.results import save_results_csv
from models.frozen_official_runs import RUNS

Key = Tuple[str, str]  # run name, dataset
RECALLS = ("R@1", "R@5", "R@10", "R@20")


def load_rows(path: Path) -> Dict[Key, Dict]:
    """Read earlier results so a partial rerun keeps completed rows."""
    if not path.exists():
        return {}
    with open(path, newline="") as handle:
        rows = list(csv.DictReader(handle))
    return {(row["trial"], row["dataset"]): row for row in rows}


def save_rows(rows: Dict[Key, Dict], path: Path, datasets: Iterable[str]) -> None:
    """Write all rows, grouped by dataset and the planned run order."""
    dataset_order = list(datasets)
    run_order = [run.name for run in RUNS]
    ordered = sorted(
        rows,
        key=lambda key: (dataset_order.index(key[1]), run_order.index(key[0])),
    )
    save_results_csv([rows[key] for key in ordered], path.stem, path)
