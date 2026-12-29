"""Evaluate the frozen official SALAD trials and write one results CSV.

The tmux command is in FrozenOfficial.md. Completed CSV rows are skipped.
Delete results/desc_cache_frozen_official after a code change that affects features.
"""
import argparse
import os
import traceback
from pathlib import Path

os.environ["XFORMERS_DISABLED"] = "1"

import torch  # noqa: E402

from baselines.evaluate import evaluate_global  # noqa: E402
from evalkit.dataset_list import DEFAULT_DATASETS  # noqa: E402
from evalkit.datasets import get_val_dataset  # noqa: E402
from evalkit.frozen_official_csv import RECALLS, load_rows, save_rows  # noqa: E402
from evalkit.frozen_official_fill import read_fill_rate, write_fill_rate  # noqa: E402
from models.frozen_official_build import build_models, load_trial_encoders  # noqa: E402
from models.frozen_official_runs import RUN_BY_NAME, RUNS  # noqa: E402

SKIP = {"MSLS_Test", "pitts250k_test"}
DATASETS = [name for name in DEFAULT_DATASETS if name not in SKIP]
IMAGE_SIZE = (322, 322)
CSV_PATH = Path("results/eval/frozen_official.csv")
CACHE_ROOT = Path("results/desc_cache_frozen_official")


def parse_args() -> argparse.Namespace:
    """Parse the command line. Defaults run every planned run and dataset."""
    parser = argparse.ArgumentParser(description="Evaluate frozen official SALAD trials")
    names = [run.name for run in RUNS]
    parser.add_argument("--runs", nargs="+", default=names, choices=names)
    parser.add_argument("--datasets", nargs="+", default=DATASETS, choices=DATASETS)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def _fill_text(model) -> str:
    """Return the salad_T2 fill rate, or an empty string for other runs."""
    rate = getattr(model, "fill_rate", None)
    return "" if rate is None else f"{rate:.6f}"


def main() -> int:
    """Evaluate unfinished runs. Return 1 if any dataset failed."""
    args = parse_args()
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available. Pass --device cpu to use the CPU.")
    args.image_size, args.save_descriptors = IMAGE_SIZE, True
    chosen = [RUN_BY_NAME[name] for name in args.runs]
    need_head = any(run.family == "salad" for run in chosen)
    dino, superpoint, head = load_trial_encoders(need_head)
    models = {run: model.to(device) for run, model in build_models(
        dino, superpoint, head, tuple(chosen)
    ).items()}
    rows, failed = load_rows(CSV_PATH), []
    db_caches = {run: {} for run in models}
    for dataset_name in args.datasets:
        for run, model in models.items():
            key = (run.name, dataset_name)
            if key in rows:
                print(f"=== skip {run.name} on {dataset_name}")
                continue
            print(f"=== {run.name} on {dataset_name}")
            args.run_name = args.model = run.name
            if hasattr(model, "reset_fill_stats"):
                model.reset_fill_stats()
            try:
                dataset = get_val_dataset(dataset_name, IMAGE_SIZE)[0]
                result, db_caches[run] = evaluate_global(
                    model, dataset, dataset_name, args,
                    CACHE_ROOT / run.name / dataset_name, db_caches[run], device,
                )
            except Exception:
                traceback.print_exc()
                failed.append(f"{run.name}/{dataset_name}")
                continue
            cache_dir = CACHE_ROOT / run.name / dataset_name
            fill_rate = _fill_text(model) or read_fill_rate(cache_dir)
            write_fill_rate(cache_dir, None if fill_rate == "" else float(fill_rate))
            row = {
                "trial": run.name,
                "max_keypoints": str(run.cap or ""),
                "dataset": dataset_name,
                "fill_rate": fill_rate,
            }
            row.update({name: result[0][name] for name in RECALLS})
            rows[key] = row
            save_rows(rows, CSV_PATH, DATASETS)
    print(f"Results: {CSV_PATH}. Failed: {', '.join(failed) or 'none'}")
    return int(bool(failed))


if __name__ == "__main__":
    raise SystemExit(main())
