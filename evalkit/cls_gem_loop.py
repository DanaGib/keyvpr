"""Loop one P1 configuration over its datasets, resuming from the CSV."""
import traceback
from pathlib import Path
from typing import Callable, Dict, List, Sequence

from evalkit.cls_gem_csv import save_rows
from evalkit.cls_gem_eval import RunContext, evaluate_one
from evalkit.cls_gem_extract import seed_shared_db


def evaluate_run(
    ctx: RunContext,
    datasets: Sequence[str],
    rows: Dict,
    csv_path: Path,
    load_dataset: Callable,
) -> List[str]:
    """Evaluate unfinished datasets and save the CSV after each one.

    Args:
        ctx: State of this configuration.
        datasets: Dataset names in evaluation order.
        rows: Completed rows, updated in place.
        csv_path: Results CSV.
        load_dataset: Callable from a dataset name to a dataset.

    Returns:
        Labels of the evaluations that failed.
    """
    run, failed = ctx.model.run, []
    for name in datasets:
        key = (run.name, name)
        try:
            if key in rows:
                print(f"=== skip {run.name} on {name}")
                if rows[key]["source"] == "fresh":
                    seed_shared_db(
                        ctx.cache_dir(name), load_dataset(name), run.dim, ctx.shared
                    )
                continue
            print(f"=== {run.name} on {name}")
            row = evaluate_one(ctx, load_dataset(name), name)
            save_rows({**rows, key: row}, csv_path)
            rows[key] = row
        except Exception:  # One bad dataset must not end an overnight run.
            traceback.print_exc()
            failed.append(f"{run.name}/{name}")
    return failed
