"""Run inference and recall for each chosen model and dataset."""
from argparse import Namespace
from pathlib import Path
from typing import Dict, List, Optional

import torch

from baselines.evaluate import evaluate_global, evaluate_two_stage
from baselines.registry import get_baseline
from evalkit.datasets import get_folder_dataset, get_val_dataset
from evalkit.predictions import predictions_row
from evalkit.salad_ckpt import load_salad_checkpoint

_RECALL_KEYS = ("R@1", "R@5", "R@10", "R@20")


def _load(name: str, ckpt: Optional[str], device: str):
    """Return ``(model, spec, cache_id)`` for one chosen model."""
    spec = get_baseline(name)
    if name == "salad":
        ckpt_path = Path(ckpt)
        cache_id = f"salad_{ckpt_path.parent.name}_{ckpt_path.stem}"
        return load_salad_checkpoint(ckpt, device), spec, cache_id
    return spec.build(device), spec, name


def _public_row(model: str, dataset: str, row: Dict) -> Dict:
    """Keep the master CSV columns from an evaluation row."""
    public = {"model": model, "dataset": dataset}
    public.update({key: row.get(key, "") for key in _RECALL_KEYS})
    return public


def _evaluate_dataset(model, spec, dataset, dataset_name, args, cache_dir, dev, db_cache):
    """Return one recall row and the updated database cache."""
    ground_truth = dataset.ground_truth
    if ground_truth is None:
        return predictions_row(model, dataset, dataset_name, args, cache_dir, dev), db_cache
    if spec.two_stage:
        rows = evaluate_two_stage(model, dataset, dataset_name, args, cache_dir, dev)
        return next(item for item in rows if item["stage"] == "rerank"), db_cache
    rows, db_cache = evaluate_global(
        model, dataset, dataset_name, args, cache_dir, db_cache, dev,
    )
    return rows[0], db_cache


def evaluate_selection(
    models: List[str],
    datasets: List[str],
    ckpt: Optional[str],
    num_workers: int,
    device: str,
    cache_root: str,
    baidu_threshold: Optional[float] = None,
    baidu_original_threshold: Optional[float] = None,
    database_folder: Optional[str] = None,
    queries_folder: Optional[str] = None,
    positive_dist_threshold: float = 25.0,
    use_labels: bool = True,
) -> List[Dict]:
    """Encode each model on each dataset and collect one recall row per pair."""
    results: List[Dict] = []
    dev = torch.device(device)
    folder_mode = database_folder is not None and queries_folder is not None
    names = ["folder_eval"] if folder_mode else datasets
    for name in models:
        model, spec, cache_id = _load(name, ckpt, device)
        args = Namespace(
            run_name=cache_id, model=name, image_size=spec.image_size,
            batch_size=spec.batch_size, num_workers=num_workers,
            save_descriptors=True, rerank_num=100, rerank_chunk=25,
        )
        db_cache: Dict = {}
        for dataset_name in names:
            print(f"Evaluating {name} on {dataset_name}")
            if folder_mode:
                dataset, _, _, _ = get_folder_dataset(
                    database_folder, queries_folder, spec.image_size,
                    positive_dist_threshold, use_labels,
                )
            else:
                dataset, _, _, _ = get_val_dataset(
                    dataset_name, spec.image_size,
                    baidu_threshold=baidu_threshold,
                    baidu_original_threshold=baidu_original_threshold,
                )
            cache_dir = Path(cache_root) / cache_id / dataset_name
            row, db_cache = _evaluate_dataset(
                model, spec, dataset, dataset_name, args, cache_dir, dev, db_cache
            )
            results.append(_public_row(name, dataset_name, row))
        del model
        if dev.type == "cuda":
            torch.cuda.empty_cache()
    return results
