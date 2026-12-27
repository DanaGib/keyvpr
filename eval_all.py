"""Run inference and recall on every default database for chosen models.

    python eval_all.py --models salad --ckpt weights/dino_salad.ckpt
    python eval_all.py --models salad --ckpt weights/dino_salad.ckpt \
        --database_folder datasets/pitts30k/images/test/database \
        --queries_folder datasets/pitts30k/images/test/queries
"""
from datetime import datetime
from pathlib import Path

import torch

from evalkit.eval_args import parse_args
from evalkit.profile import write_profile
from evalkit.results import save_results_csv
from evalkit.runner import evaluate_selection
from evalkit.selection import parse_models, require_salad_ckpt


def main() -> None:
    """Evaluate every selected model on named datasets or two folders."""
    args = parse_args()
    models = parse_models(args.models)
    require_salad_ckpt(models, args.ckpt)
    torch.backends.cudnn.benchmark = True
    rows = evaluate_selection(
        models, args.datasets, args.ckpt, args.num_workers, args.device,
        args.cache_dir, args.baidu_threshold, args.baidu_original_threshold,
        args.database_folder, args.queries_folder,
        args.positive_dist_threshold, not args.no_labels,
    )
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = Path(args.csv) if args.csv else Path("results/eval") / f"{stamp}.csv"
    print(f"Recall CSV saved to {save_results_csv(rows, stamp, csv_path)}")
    if args.profile:
        profile_path = Path("results/profile") / f"{stamp}.csv"
        print(f"Profile CSV saved to {write_profile(models, args.ckpt, args.device, profile_path)}")


if __name__ == "__main__":
    main()
