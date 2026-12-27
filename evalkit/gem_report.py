"""Paired rank-1 comparisons between cached GeM runs.

    python -m evalkit.gem_report --dataset pitts30k_test \
        --runs G1=<run_dir_name> G2=<run_dir_name> --pairs G1-G2

Descriptors must already be cached by ``eval_all.py`` for each ``last.ckpt``.
"""
import argparse
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
from scipy.stats import binomtest

from evalkit.datasets import get_val_dataset
from evalkit.rank_report import (
    compare_rankings, first_positive_ranks, rankings_from_descriptors,
)


def mcnemar_p(gains: int, harms: int) -> float:
    """Return the exact two-sided McNemar p-value for paired rank-1 outcomes."""
    changed = gains + harms
    return 1.0 if changed == 0 else float(binomtest(gains, changed, 0.5).pvalue)


def compare_pair(ranks: Dict[str, np.ndarray], first: str, second: str) -> Dict:
    """Compare ``first`` against ``second`` on the same queries.

    Returns:
        R@1 of ``first`` minus ``second`` in points, the queries only one of
        them gets right, and the McNemar p-value.
    """
    counts = compare_rankings(ranks[second], ranks[first])
    gains, harms = counts["rank1_gains"], counts["rank1_harms"]
    return {
        "pair": f"{first} - {second}",
        "diff": 100.0 * (gains - harms) / counts["queries"],
        "gained": gains,
        "lost": harms,
        "p": mcnemar_p(gains, harms),
    }


def load_ranks(cache_dir: Path, ground_truth: Sequence, k: int = 20) -> np.ndarray:
    """Return first-positive ranks from one run's cached descriptors."""
    database = np.load(cache_dir / "database_descriptors.npy")
    queries = np.load(cache_dir / "queries_descriptors.npy")
    if len(queries) != len(ground_truth):
        raise ValueError(f"{cache_dir} has {len(queries)} queries, not {len(ground_truth)}")
    return first_positive_ranks(
        rankings_from_descriptors(database, queries, k), ground_truth
    )


def format_report(ranks: Dict[str, np.ndarray], pairs: List[str]) -> str:
    """Return Markdown tables of recalls and paired comparisons."""
    lines = ["| Run | R@1 | R@5 | R@10 |", "|---|---|---|---|"]
    for name, rank in ranks.items():
        cells = " | ".join(f"{100 * (rank <= k).mean():.2f}" for k in (1, 5, 10))
        lines.append(f"| {name} | {cells} |")
    lines += ["", "| Pair | R@1 diff | Gained | Lost | McNemar p |", "|---|---|---|---|---|"]
    for pair in pairs:
        row = compare_pair(ranks, *pair.split("-"))
        lines.append(
            f"| {row['pair']} | {row['diff']:+.2f} | {row['gained']} "
            f"| {row['lost']} | {row['p']:.2g} |"
        )
    return "\n".join(lines)


def main() -> None:
    """Print the report for the requested runs."""
    parser = argparse.ArgumentParser(description="Paired GeM run comparison")
    parser.add_argument("--dataset", default="pitts30k_test")
    parser.add_argument("--runs", nargs="+", required=True, help="NAME=run_dir_name")
    parser.add_argument("--pairs", nargs="+", default=["G3-G4", "G3-G2", "G1-G2", "G2-G5"])
    parser.add_argument("--cache_dir", default="results/desc_cache_gem")
    args = parser.parse_args()
    ground_truth = get_val_dataset(args.dataset)[3]
    ranks = {}
    for item in args.runs:
        name, run = item.split("=", 1)
        cache = Path(args.cache_dir) / f"salad_{run}_last" / args.dataset
        ranks[name] = load_ranks(cache, ground_truth)
    print(format_report(ranks, args.pairs))


if __name__ == "__main__":
    main()
