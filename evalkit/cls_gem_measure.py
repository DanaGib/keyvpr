"""Fallback keypoint counting and per-run encoding latency for the P1 study."""
from argparse import Namespace
from pathlib import Path

import numpy as np
import torch

from compare.encode_time import WARMUP_BATCHES, time_encode
from evalkit.cls_gem_stats import (
    Counts, load_counts, read_json, save_counts, write_json,
)
from utils.extraction import extract_descriptors

TIMING_DATASET = "MSLS"
TIMING_BATCH = 16
TIMED_BATCHES = 8


class CountOnly(torch.nn.Module):
    """Return each image's keypoint count in place of a descriptor."""

    def __init__(self, superpoint: torch.nn.Module) -> None:
        """Store the shared detector."""
        super().__init__()
        self.superpoint = superpoint

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Return counts shaped ``[B, 1]``."""
        return self.superpoint.detect(images)[2].sum(dim=1, keepdim=True).float()


def ensure_counts(
    cache_root: Path, dataset_name: str, dataset, superpoint, args, device
) -> Counts:
    """Load stored counts, or run SuperPoint alone when none exist."""
    counts = load_counts(cache_root, dataset_name, dataset)
    if counts is not None:
        return counts
    print(f"Counting keypoints on {dataset_name} with SuperPoint only")
    loader = Namespace(
        batch_size=args.batch_size, num_workers=args.num_workers,
        save_descriptors=False,
    )
    model = CountOnly(superpoint).to(device)
    db, query, _, _ = extract_descriptors(
        model, device, dataset, loader, Path(cache_root) / "unused", {}
    )
    counts = (db[:, 0].astype(np.int64), query[:, 0].astype(np.int64))
    save_counts(cache_root, dataset_name, counts)
    return counts


def timing_images(dataset, device: torch.device) -> torch.Tensor:
    """Load the fixed leading database images used to time every run."""
    total = TIMING_BATCH * (WARMUP_BATCHES + TIMED_BATCHES)
    return torch.stack([dataset[i][0] for i in range(total)]).to(device)


def encode_latency(model, run_dir: Path, load_images, device: torch.device) -> float:
    """Return milliseconds per image for one run, measured once and saved.

    Args:
        model: ``ClsGeM`` on ``device``.
        run_dir: Cache folder of this run.
        load_images: Callable returning the fixed timing images.
        device: Torch device.
    """
    path = Path(run_dir) / "timing.json"
    saved = read_json(path)
    if saved is not None:
        return float(saved["encode_ms_per_image"])
    latency = time_encode(model, load_images(), TIMING_BATCH, device)
    model.pop_counts()
    write_json(path, {"encode_ms_per_image": latency})
    return latency
