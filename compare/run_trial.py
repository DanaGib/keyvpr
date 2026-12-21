"""CLI for the pretrained VPR comparison trial.

    python -m compare.run_trial --phase compute
    python -m compare.run_trial --phase recalls
    python -m compare.run_trial --phase all
"""
import argparse
import csv
from pathlib import Path
from typing import Dict, Sequence

import torch

from evalkit.dataset_list import DEFAULT_DATASETS
from compare.constants import TRIAL_MODELS
from compare.run_compute import run_compute
from compare.run_recalls import run_recalls

COMPUTE_CSV = Path("logs/eval/compare_compute.csv")
RECALL_CSV = Path("logs/eval/compare_recalls.csv")


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for the comparison trial."""
    parser = argparse.ArgumentParser(
        description="Pretrained VPR comparison trial",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--phase", choices=("compute", "recalls", "all"), default="compute",
        help="compute = sizes/times; recalls = R@1..50; all = both.",
    )
    parser.add_argument("--models", nargs="+", default=TRIAL_MODELS)
    parser.add_argument("--val_datasets", nargs="+", default=DEFAULT_DATASETS)
    parser.add_argument("--num_workers", type=int, default=16)
    parser.add_argument("--compute_csv", type=Path, default=COMPUTE_CSV)
    parser.add_argument("--recall_csv", type=Path, default=RECALL_CSV)
    parser.add_argument(
        "--desc_cache_dir", type=Path, default=Path("logs/desc_cache"),
    )
    parser.add_argument("--device", type=str, default="cuda")
    return parser.parse_args()


def write_csv(path: Path, rows: Sequence[Dict]) -> None:
    """Overwrite ``path`` with ``rows`` (header from the first row's keys)."""
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} rows to {path}")


def main() -> None:
    """Run the requested trial phase and write Excel-ready CSVs."""
    args = parse_args()
    device = torch.device(args.device)
    if args.phase in ("compute", "all"):
        rows = run_compute(list(args.models), device)
        write_csv(args.compute_csv, rows)
    if args.phase in ("recalls", "all"):
        run_recalls(
            models=list(args.models),
            datasets=list(args.val_datasets),
            device=device,
            csv_path=args.recall_csv,
            cache_root=args.desc_cache_dir,
            num_workers=args.num_workers,
        )


if __name__ == "__main__":
    main()
