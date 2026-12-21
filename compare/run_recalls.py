"""Global-only recall evaluation for the comparison trial."""
from argparse import Namespace
from pathlib import Path
from typing import Dict, List

import torch

from baselines.evaluate import evaluate_global
from baselines.registry import get_baseline
from evalkit.datasets import get_val_dataset
from evalkit.results import save_results_csv


def run_recalls(
    models: List[str],
    datasets: List[str],
    device: torch.device,
    csv_path: Path,
    cache_root: Path,
    num_workers: int,
) -> List[Dict]:
    """Evaluate each model on each dataset with global descriptors only.

    SelaVPR is still two-stage in the registry, but this trial records the
    global stage only so descriptor-dim comparisons stay apples-to-apples.

    Args:
        models: Registry keys.
        datasets: Keys understood by ``eval.get_val_dataset``.
        device: Inference device.
        csv_path: Output CSV path.
        cache_root: Root for descriptor ``.npy`` caches.
        num_workers: DataLoader workers.

    Returns:
        Flattened list of recall rows.
    """
    results: List[Dict] = []
    for name in models:
        spec = get_baseline(name)
        print(f"\nLoading {name} at {spec.image_size}, batch {spec.batch_size}")
        model = spec.build(str(device))
        args = Namespace(
            run_name=name,
            model=name,
            image_size=spec.image_size,
            batch_size=spec.batch_size,
            num_workers=num_workers,
            save_descriptors=True,
        )
        db_cache: Dict = {}
        for dataset_name in datasets:
            print(f"\nEvaluating {name} on {dataset_name}")
            dataset, _, _, _ = get_val_dataset(dataset_name, spec.image_size)
            cache_dir = cache_root / name / dataset_name
            rows, db_cache = evaluate_global(
                model, dataset, dataset_name, args, cache_dir, db_cache, device
            )
            results.extend(rows)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    if results:
        save_results_csv(results, "compare_recalls", csv_path=csv_path)
        print(f"\nRecall CSV saved to {csv_path}")
    return results
