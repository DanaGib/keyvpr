"""Paired rank-1 comparisons between cached GeM runs of one recipe and seed."""
import argparse
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
from omegaconf import OmegaConf

from evalkit.datasets import get_val_dataset
from evalkit.paired_stats import compare_hits
from evalkit.rank_report import first_positive_ranks, rankings_from_descriptors
from models.gem_recipe import apply_legacy_recipe, recipe_name

RUNS_ROOT = Path("logs/checkpoints")


def run_identity(run: str, runs_root: Path = RUNS_ROOT) -> Dict:
    """Return experiment, recipe, keypoint cap and seed of a saved run.

    Raises:
        ValueError: If the folder name contradicts the saved config.
    """
    cfg = apply_legacy_recipe(OmegaConf.load(runs_root / run / "config.yaml"))
    name = str(cfg.wandb.run_name)
    if not run.startswith(name + "_"):
        raise ValueError(f"Run folder {run} does not belong to run name {name}")
    cap = (cfg.model.get("superpoint") or {}).get("max_keypoints")
    return {
        "experiment": str(cfg.model.experiment),
        "recipe": recipe_name(cfg.model),
        "cap": None if cfg.model.experiment == "G1" else int(cap),
        "seed": cfg.training.get("seed"),
    }


def check_comparable(identities: Dict[str, Dict]) -> None:
    """Raise if runs differ in recipe or seed, which a paired test assumes equal."""
    for key in ("recipe", "seed"):
        values = {i[key] for i in identities.values()}
        if len(values) > 1:
            raise ValueError(f"Runs mix {key} values {values}")


def query_groups(dataset_name: str, dataset) -> List:
    """Return a location id per query. Pitts30k names start with the UTM position."""
    if dataset_name.lower().startswith("pitts"):
        return [tuple(Path(p).name.split("@")[1:3]) for p in dataset.qImages]
    return list(range(dataset.num_queries))


def load_ranks(cache_dir: Path, ground_truth: Sequence, k: int = 20) -> np.ndarray:
    """Return first-positive ranks from one run's cached descriptors."""
    database = np.load(cache_dir / "database_descriptors.npy")
    queries = np.load(cache_dir / "queries_descriptors.npy")
    if len(queries) != len(ground_truth):
        raise ValueError(f"{cache_dir} has {len(queries)} queries, not {len(ground_truth)}")
    return first_positive_ranks(rankings_from_descriptors(database, queries, k), ground_truth)


def format_report(
    ranks: Dict[str, np.ndarray], identities: Dict[str, Dict], pairs: List[str], groups
) -> str:
    """Return Markdown tables of run identities, recalls and paired comparisons."""
    lines = ["| Run | Variant | Recipe | Cap | Seed | R@1 | R@5 | R@20 |", "|---|---|---|---|---|---|---|---|"]
    for name, rank in ranks.items():
        i = identities[name]
        cells = [i["experiment"], i["recipe"], i["cap"] or "-", i["seed"]]
        cells += [f"{100 * (rank <= k).mean():.2f}" for k in (1, 5, 20)]
        lines.append(f"| {name} | " + " | ".join(map(str, cells)) + " |")
    lines += ["", "| Pair | R@1 diff | 95% CI | Gained | Lost | McNemar p |", "|---|---|---|---|---|---|"]
    for pair in pairs:
        first, second = pair.split("-")
        r = compare_hits(ranks[first] == 1, ranks[second] == 1, groups)
        lines.append(f"| {pair} | {r['diff']:+.2f} | [{r['ci_low']:+.2f}, "
                     f"{r['ci_high']:+.2f}] | {r['gained']} | {r['lost']} | {r['p']:.2g} |")
    return "\n".join(lines)


def main() -> None:
    """Print the report for the requested runs."""
    parser = argparse.ArgumentParser(description="Paired GeM run comparison")
    parser.add_argument("--dataset", default="pitts30k_test")
    parser.add_argument("--runs", nargs="+", required=True, help="NAME=run_dir_name")
    parser.add_argument("--pairs", nargs="+", default=["G3-G4", "G3-G2", "G2-G5", "G2-G1"])
    parser.add_argument("--cache_dir", default="results/desc_cache_gem_v2")
    args = parser.parse_args()
    dataset, _, _, ground_truth = get_val_dataset(args.dataset)
    pairs = dict(item.split("=", 1) for item in args.runs)
    identities = {name: run_identity(run) for name, run in pairs.items()}
    check_comparable(identities)
    ranks = {
        name: load_ranks(Path(args.cache_dir) / f"salad_{run}_last" / args.dataset, ground_truth)
        for name, run in pairs.items()
    }
    print(format_report(ranks, identities, args.pairs, query_groups(args.dataset, dataset)))


if __name__ == "__main__":
    main()
