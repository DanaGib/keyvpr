"""Evaluate the P1 CLS configurations and write one incremental results CSV.

Launch with scripts/cls_gem_eval.sh. Completed CSV rows are skipped.
"""
import argparse
import os
from pathlib import Path

# The installed xFormers attention kernel crashes on these GPUs.
os.environ["XFORMERS_DISABLED"] = "1"

import torch  # noqa: E402

from evalkit.cls_gem_csv import load_rows  # noqa: E402
from evalkit.cls_gem_eval import RunContext  # noqa: E402
from evalkit.cls_gem_loop import evaluate_run  # noqa: E402
from evalkit.cls_gem_measure import (  # noqa: E402
    TIMING_DATASET, encode_latency, timing_images,
)
from evalkit.cls_gem_preflight import run_preflight  # noqa: E402
from evalkit.datasets import get_val_dataset  # noqa: E402
from models.cls_gem import ClsGeM  # noqa: E402
from models.cls_gem_runs import (  # noqa: E402
    DATASETS, IMAGE_SIZE, RUN_BY_NAME, launch_order,
)
from models.reace_gem import build_encoders  # noqa: E402

CSV_PATH = Path("results/eval/cls_gem.csv")
CACHE_ROOT = Path("results/desc_cache_cls_gem")


def parse_args() -> argparse.Namespace:
    """Parse the command line. Defaults run the whole matrix."""
    parser = argparse.ArgumentParser(description="Evaluate the P1 CLS study")
    names = list(launch_order())
    parser.add_argument("--runs", nargs="+", default=names, choices=names)
    parser.add_argument(
        "--datasets", nargs="+", default=list(DATASETS), choices=DATASETS
    )
    parser.add_argument(
        "--preflight", action="store_true",
        help="Only run the sanity checks with real weights",
    )
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def load_dataset(name: str):
    """Build one dataset with the shared 322x322 preprocessing."""
    return get_val_dataset(name, IMAGE_SIZE)[0]


def build_context(name: str, args, encoders, device: torch.device) -> RunContext:
    """Build one configuration and measure its encoding latency."""
    model = ClsGeM(RUN_BY_NAME[name], *encoders).to(device)
    latency = encode_latency(
        model, CACHE_ROOT / name,
        lambda: timing_images(load_dataset(TIMING_DATASET), device), device,
    )
    return RunContext(
        model, encoders[1], device, latency, CACHE_ROOT,
        batch_size=args.batch_size, num_workers=args.num_workers,
    )


def main() -> int:
    """Run preflight or the chosen runs. Return 1 if any dataset failed."""
    args = parse_args()
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available. Pass --device cpu to use the CPU.")
    rows = load_rows(CSV_PATH)
    pending = [
        run for run in args.runs
        if any((run, name) not in rows for name in args.datasets)
    ]
    if not args.preflight and not pending:
        print(f"All requested rows are complete in {CSV_PATH}")
        return 0
    encoders = tuple(module.to(device) for module in build_encoders())
    if args.preflight:
        dataset = load_dataset(TIMING_DATASET)
        run_preflight(*encoders, dataset, TIMING_DATASET, device)
        return 0
    failed = []
    for name in pending:
        ctx = build_context(name, args, encoders, device)
        failed += evaluate_run(ctx, args.datasets, rows, CSV_PATH, load_dataset)
    print(f"Results: {CSV_PATH}. Failed: {', '.join(failed) or 'none'}")
    return int(bool(failed))


if __name__ == "__main__":
    raise SystemExit(main())
