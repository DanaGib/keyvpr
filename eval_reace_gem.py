"""Evaluate the ReACE-style GeM trials and write one results CSV.

The tmux command is in ReaceGeM.md. Rerunning reuses cached descriptors, so
delete results/desc_cache_reace_gem after a code change that affects features.
"""
import argparse
import csv
import os
import traceback
from pathlib import Path
from typing import Dict, Tuple

# The installed xFormers attention kernel crashes on these GPUs. DINOv2 reads
# this variable at import time, so it is set before the model imports.
os.environ["XFORMERS_DISABLED"] = "1"

import torch  # noqa: E402

from baselines.evaluate import evaluate_global  # noqa: E402
from evalkit.dataset_list import DEFAULT_DATASETS  # noqa: E402
from evalkit.datasets import get_val_dataset  # noqa: E402
from evalkit.results import save_results_csv  # noqa: E402
from models.reace_gem import RUNS, ReaceGeM, build_encoders  # noqa: E402

DATASETS = [name for name in DEFAULT_DATASETS if name != "MSLS_Test"]  # No labels.
IMAGE_SIZE = (322, 322)
CSV_PATH = Path("results/eval/reace_gem.csv")
CACHE_ROOT = Path("results/desc_cache_reace_gem")
RECALLS = ("R@1", "R@5", "R@10", "R@20")
Key = Tuple[str, str, str]  # trial, max_keypoints, dataset


def parse_args() -> argparse.Namespace:
    """Parse the command line. The defaults run every trial on every dataset."""
    parser = argparse.ArgumentParser(description="Evaluate the ReACE-style GeM trials")
    trials = sorted({run.trial for run in RUNS})
    parser.add_argument("--trials", nargs="+", default=trials, choices=trials)
    parser.add_argument("--datasets", nargs="+", default=DATASETS, choices=DATASETS)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def load_rows(path: Path) -> Dict[Key, Dict]:
    """Read earlier results, so a partial rerun keeps the other rows."""
    if not path.exists():
        return {}
    with open(path, newline="") as handle:
        rows = list(csv.DictReader(handle))
    return {(r["trial"], r["max_keypoints"], r["dataset"]): r for r in rows}


def save_rows(rows: Dict[Key, Dict], path: Path) -> None:
    """Write all rows to the single CSV, grouped by dataset in run order."""
    runs = [(run.trial, str(run.cap or "")) for run in RUNS]
    order = sorted(rows, key=lambda k: (DATASETS.index(k[2]), runs.index(k[:2])))
    save_results_csv([rows[key] for key in order], path.stem, path)


def main() -> int:
    """Evaluate the chosen runs. Return 1 if any run failed on a dataset."""
    args = parse_args()
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available. Pass --device cpu to use the CPU.")
    args.image_size, args.save_descriptors = IMAGE_SIZE, True
    dino, superpoint = build_encoders()
    models = {
        run: ReaceGeM(run, dino, superpoint).to(device)
        for run in RUNS if run.trial in args.trials
    }
    db_caches = {run: {} for run in models}  # Datasets can share a database.
    rows, failed = load_rows(CSV_PATH), []
    for dataset_name in args.datasets:
        for run, model in models.items():
            print(f"=== {run.name} on {dataset_name}")
            args.run_name = args.model = run.name
            try:
                dataset = get_val_dataset(dataset_name, IMAGE_SIZE)[0]
                result, db_caches[run] = evaluate_global(
                    model, dataset, dataset_name, args,
                    CACHE_ROOT / run.name / dataset_name, db_caches[run], device,
                )
            except Exception:  # One bad dataset must not end an overnight run.
                traceback.print_exc()
                failed.append(f"{run.name}/{dataset_name}")
                continue
            cap = str(run.cap or "")
            row = {"trial": run.trial, "max_keypoints": cap, "dataset": dataset_name}
            row.update({key: result[0][key] for key in RECALLS})
            rows[(run.trial, cap, dataset_name)] = row
            save_rows(rows, CSV_PATH)
    print(f"Results: {CSV_PATH}. Failed: {', '.join(failed) or 'none'}")
    return int(bool(failed))


if __name__ == "__main__":
    raise SystemExit(main())
