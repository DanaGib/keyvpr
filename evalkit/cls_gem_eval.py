"""Evaluate one P1 configuration on one dataset."""
import time
from argparse import Namespace
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict

import numpy as np
import torch

from baselines.evaluate import evaluate_global
from evalkit import cls_gem_reuse as reuse
from evalkit.cls_gem_csv import make_row
from evalkit.cls_gem_extract import extract_with_stats
from evalkit.cls_gem_measure import ensure_counts
from evalkit.cls_gem_stats import keypoint_columns, load_counts, save_counts
from models.cls_gem_runs import IMAGE_SIZE


@dataclass
class RunContext:
    """State shared by every dataset of one configuration."""

    model: torch.nn.Module
    superpoint: torch.nn.Module
    device: torch.device
    encode_ms: float
    cache_root: Path = Path("results/desc_cache_cls_gem")
    old_csv: Path = reuse.OLD_CSV
    old_cache: Path = reuse.OLD_CACHE
    batch_size: int = 32
    num_workers: int = 8
    shared: Dict = field(default_factory=dict)

    def cache_dir(self, dataset_name: str) -> Path:
        """Return the cache folder of this run on one dataset."""
        return Path(self.cache_root) / self.model.run.name / dataset_name

    def args(self) -> Namespace:
        """Return the settings ``evaluate_global`` expects."""
        name = self.model.run.name
        return Namespace(
            run_name=name, model=name, image_size=IMAGE_SIZE, save_descriptors=True,
            batch_size=self.batch_size, num_workers=self.num_workers,
        )


def _fresh(ctx: RunContext, dataset, dataset_name: str):
    """Extract descriptors, compute recalls, and time both steps."""
    args, cache_dir = ctx.args(), ctx.cache_dir(dataset_name)
    stats = extract_with_stats(
        ctx.model, dataset, args, cache_dir, ctx.shared, ctx.device
    )
    start = time.perf_counter()
    # Descriptors are on disk now, so this call only retrieves and scores.
    result, _ = evaluate_global(
        ctx.model, dataset, dataset_name, args, cache_dir, {}, ctx.device
    )
    runtime = stats["extract_s"] + time.perf_counter() - start
    counts = None
    if stats["db_counts"] is not None:
        counts = (np.asarray(stats["db_counts"]), np.asarray(stats["query_counts"]))
        if load_counts(ctx.cache_root, dataset_name, dataset) is None:
            save_counts(ctx.cache_root, dataset_name, counts)
    return result[0], counts, runtime


def evaluate_one(ctx: RunContext, dataset, dataset_name: str) -> Dict:
    """Return the CSV row for one dataset, reusing an identical earlier result."""
    run = ctx.model.run
    recalls = reuse.find_reusable(
        run, dataset_name, dataset, ctx.old_csv, ctx.old_cache
    )
    if recalls is None:
        recalls, counts, runtime = _fresh(ctx, dataset, dataset_name)
        source = "fresh"
    else:
        print(f"Reusing recalls from {ctx.old_csv}")
        counts, runtime, source = None, None, reuse.SOURCE
        if run.sampled:
            counts = ensure_counts(
                ctx.cache_root, dataset_name, dataset, ctx.superpoint, ctx.args(),
                ctx.device,
            )
    columns = keypoint_columns(counts, run.cap)
    return make_row(run, dataset_name, recalls, columns, runtime, ctx.encode_ms, source)
