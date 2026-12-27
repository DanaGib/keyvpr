"""Command-line arguments for named and two-folder evaluation."""
import argparse

import torch

from evalkit.dataset_list import DEFAULT_DATASETS, KNOWN_DATASETS
from evalkit.selection import MODEL_NAMES


def parse_args() -> argparse.Namespace:
    """Parse the evaluation command."""
    parser = argparse.ArgumentParser(
        description="Inference and recall for one or more VPR models",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--models", nargs="+", required=True, choices=MODEL_NAMES)
    parser.add_argument("--ckpt", default=None, help="Required when salad is selected.")
    parser.add_argument(
        "--datasets", nargs="+", default=list(DEFAULT_DATASETS), choices=KNOWN_DATASETS
    )
    parser.add_argument("--database_folder", default=None)
    parser.add_argument("--queries_folder", default=None)
    parser.add_argument("--positive_dist_threshold", type=float, default=25.0)
    parser.add_argument("--no_labels", action="store_true")
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--cache_dir", default="results/desc_cache")
    parser.add_argument("--csv", default=None, help="Recall CSV path.")
    parser.add_argument("--profile", action="store_true")
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--baidu_threshold", type=float, default=None)
    parser.add_argument("--baidu_original_threshold", type=float, default=None)
    args = parser.parse_args()
    folders = (args.database_folder, args.queries_folder)
    if any(folders) and not all(folders):
        parser.error("Set both --database_folder and --queries_folder.")
    return args
