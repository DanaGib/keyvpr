"""Recall CSV writing for one evaluation run."""
import csv
from pathlib import Path
from typing import Dict, List, Optional

RECALL_COLUMNS = ["model", "dataset", "R@1", "R@5", "R@10", "R@20"]


def save_results_csv(
    results: List[Dict], run_name: str, csv_path: Optional[Path] = None,
) -> Path:
    """Write result rows to one CSV, replacing any file at the same path.

    Args:
        results: One dictionary per row. Every row must share the first row's keys.
        run_name: Filename stem used when ``csv_path`` is omitted.
        csv_path: Explicit output path.

    Returns:
        Path of the written CSV.

    Raises:
        ValueError: If ``results`` is empty.
    """
    if not results:
        raise ValueError("No results to write")
    if csv_path is None:
        csv_path = Path("results/eval") / f"{run_name}.csv"
    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)
    return csv_path
