"""Single-pass extraction of SelaVPR global descriptors and dense local features.

Local features are bulky: a 61x61 grid of 128-dim vectors is 0.95 MB per image
in float16, so the largest evaluation set (MSLS_Challenge_Test, ~66k images)
needs about 63 GB. They are staged in a disk-backed memmap rather than held in
RAM, keeping memory bounded regardless of dataset size.
"""
import logging
from pathlib import Path
from typing import Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

logger = logging.getLogger(__name__)

LOCAL_GRID = (61, 61, 128)


def open_local_store(
    cache_dir: Path, num_images: int, grid: Tuple[int, ...]
) -> Tuple[np.memmap, Path]:
    """Create a fresh disk-backed float16 array for per-image local features.

    Any store left behind by an interrupted run is discarded, since a partially
    written file would silently corrupt re-ranking.

    Returns:
        Tuple of (memmap of shape (num_images, *grid), backing file path).
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / "local_features.dat"
    if path.exists():
        path.unlink()
    size_gb = num_images * int(np.prod(grid)) * 2 / 1024**3
    logger.info("Staging %d local feature maps (%.1f GB) at %s", num_images, size_gb, path)
    store = np.memmap(path, dtype=np.float16, mode="w+", shape=(num_images, *grid))
    return store, path


def extract_global_and_local(
    model: torch.nn.Module,
    dataset,
    device: torch.device,
    batch_size: int,
    num_workers: int,
    cache_dir: Path,
) -> Tuple[np.ndarray, np.memmap, Path]:
    """Run one inference pass collecting both of the model's output heads.

    Datasets order their images database-first, so rows [0, num_references) of
    both returned arrays are the database and the remainder are the queries.

    Args:
        model: A SelaVPRModel exposing forward_both(images) -> (local, global).
        dataset: Val dataset whose __getitem__ returns (image_tensor, index).
        device: Inference device.
        batch_size: DataLoader batch size.
        num_workers: DataLoader worker count.
        cache_dir: Directory for the local feature memmap.

    Returns:
        Tuple of (global descriptors as float32, local feature memmap, path).
    """
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        shuffle=False,
    )
    # Both stores are allocated from the first batch's actual output shapes,
    # so the model stays the single source of truth for its feature dimensions.
    store, path, global_desc = None, None, None

    # Half precision is a GPU inference optimisation; on CPU it is both slower
    # and unsupported for some ops, so it is enabled only where it belongs.
    with torch.inference_mode():
        with torch.autocast(device_type=device.type, dtype=torch.float16,
                            enabled=(device.type == "cuda")):
            for images, indices in tqdm(loader, desc="Global + local features"):
                local, glob = model.forward_both(images.to(device))
                rows = indices.numpy()
                if store is None:
                    global_desc = np.empty((len(dataset), glob.shape[1]), dtype=np.float32)
                    store, path = open_local_store(
                        cache_dir, len(dataset), tuple(local.shape[1:])
                    )
                global_desc[rows] = glob.float().cpu().numpy()
                store[rows] = local.half().cpu().numpy()

    if store is None:
        raise ValueError(f"Dataset produced no batches (len={len(dataset)})")
    store.flush()
    return global_desc, store, path
