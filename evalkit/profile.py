"""Optional encode-time, retrieval-time, and descriptor-size CSV."""
from pathlib import Path
from typing import List, Optional

import torch

from baselines.registry import get_baseline
from compare.constants import N_LARGE, N_SMALL
from compare.encode_time import load_bench_images, time_encode
from compare.model_stats import param_count, static_row
from compare.retrieve_time import time_retrieve
from compare.run_compute import encode_batch_size
from evalkit.results import save_results_csv
from evalkit.salad_ckpt import load_salad_checkpoint

_ENCODE_BATCHES = 8 + 32


def write_profile(
    models: List[str], ckpt: Optional[str], device: str, csv_path: Path,
) -> Path:
    """Time encoding and retrieval for the chosen models.

    Args:
        models: Registry names. SALAD is loaded from ``ckpt``.
        ckpt: SALAD checkpoint path.
        device: Torch device string.
        csv_path: Output CSV path.

    Returns:
        The written CSV path.
    """
    dev = torch.device(device)
    rows = []
    for name in models:
        spec = get_baseline(name)
        if name == "salad":
            model = load_salad_checkpoint(ckpt, device)
        else:
            model = spec.build(device)
        n_params = param_count(model)
        batch = encode_batch_size(name, spec.batch_size)
        images, img_src = load_bench_images(spec.image_size, batch * _ENCODE_BATCHES, dev)
        with torch.inference_mode():
            dim = int(model(images[:batch]).shape[1])
        encode_ms = time_encode(model, images, batch, dev)
        del model, images
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        ret_10k, note_10k = time_retrieve(dim, N_SMALL)
        ret_1m, note_1m = time_retrieve(dim, N_LARGE)
        row = static_row(name, dim, spec.image_size, n_params)
        row.update({
            "encode_ms_per_query": round(encode_ms, 3),
            "retrieve_ms_per_query_N10k": round(ret_10k, 4),
            "retrieve_ms_per_query_N1M": round(ret_1m, 4),
            "notes": f"images={img_src}; N10k={note_10k}; N1M={note_1m}",
        })
        rows.append(row)
    return save_results_csv(rows, csv_path.stem, csv_path)
