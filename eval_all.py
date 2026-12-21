"""Run inference and recall on every default database for chosen models.

    python eval_all.py --models salad --ckpt weights/dino_salad.ckpt
    python eval_all.py --models selavpr cricavpr mixvpr_4096
    python eval_all.py --models cricavpr --datasets SPED Nordland
    python eval_all.py --models selavpr --profile
"""
import argparse
from datetime import datetime
from pathlib import Path

import torch

from evalkit.dataset_list import DEFAULT_DATASETS, KNOWN_DATASETS
from evalkit.profile import write_profile
from evalkit.results import save_results_csv
from evalkit.runner import evaluate_selection
from evalkit.selection import MODEL_NAMES, parse_models, require_salad_ckpt


def parse_args() -> argparse.Namespace:
    """Parse the evaluation command."""
    parser = argparse.ArgumentParser(
        description="Inference and recall for one or more VPR models",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--models", nargs="+", required=True, choices=MODEL_NAMES)
    parser.add_argument("--ckpt", default=None, help="Required when salad is selected.")
    parser.add_argument("--datasets", nargs="+", default=list(DEFAULT_DATASETS), choices=KNOWN_DATASETS)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--cache_dir", default="results/desc_cache")
    parser.add_argument("--csv", default=None, help="Recall CSV path.")
    parser.add_argument("--profile", action="store_true", help="Also write a timing CSV.")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--baidu_threshold", type=float, default=None)
    parser.add_argument("--baidu_original_threshold", type=float, default=None)
    return parser.parse_args()


def main() -> None:
    """Evaluate every selected model on the selected databases."""
    args = parse_args()
    models = parse_models(args.models)
    require_salad_ckpt(models, args.ckpt)
    torch.backends.cudnn.benchmark = True
    rows = evaluate_selection(
        models, args.datasets, args.ckpt, args.num_workers, args.device,
        args.cache_dir, args.baidu_threshold, args.baidu_original_threshold,
    )
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = Path(args.csv) if args.csv else Path("results/eval") / f"{stamp}.csv"
    print(f"Recall CSV saved to {save_results_csv(rows, stamp, csv_path)}")
    if args.profile:
        profile_path = Path("results/profile") / f"{stamp}.csv"
        print(f"Profile CSV saved to {write_profile(models, args.ckpt, args.device, profile_path)}")


if __name__ == "__main__":
    main()
