"""Build one compute-CSV row per registered trial model."""
from typing import Dict, List

import torch

from baselines.registry import get_baseline
from compare.constants import N_LARGE, N_SMALL
from compare.encode_time import load_bench_images, time_encode
from compare.model_stats import param_count, static_row
from compare.retrieve_time import time_retrieve

ENCODE_BATCHES = 8 + 32  # warmup + timed, must match encode_time.py


def _device_name(device: torch.device) -> str:
    """Human-readable GPU name, or ``cpu``."""
    if device.type != "cuda":
        return "cpu"
    return torch.cuda.get_device_name(device)


def encode_batch_size(model_name: str, spec_batch: int) -> int:
    """CricaVPR must run at 16; everyone else is timed per query (batch 1)."""
    return spec_batch if model_name == "cricavpr" else 1


def run_compute(models: List[str], device: torch.device) -> List[Dict]:
    """Return compute rows for ``models`` on ``device``.

    Args:
        models: Registry keys to benchmark.
        device: CUDA device for encoding (retrieve is CPU IndexFlatIP).

    Returns:
        Excel-ready compute rows.
    """
    gpu = _device_name(device)
    rows: List[Dict] = []
    for name in models:
        spec = get_baseline(name)
        model = spec.build(str(device))
        n_params = param_count(model)
        enc_bs = encode_batch_size(name, spec.batch_size)
        n_images = max(enc_bs * ENCODE_BATCHES, enc_bs)
        images, img_src = load_bench_images(spec.image_size, n_images, device)
        with torch.inference_mode():
            out_dim = int(model(images[:enc_bs]).shape[1])
        if out_dim != spec.descriptor_dim:
            raise AssertionError(
                f"{name}: expected dim {spec.descriptor_dim}, got {out_dim}"
            )
        encode_ms = time_encode(model, images, enc_bs, device)
        del model, images
        if device.type == "cuda":
            torch.cuda.empty_cache()
        ret_10k, note_10k = time_retrieve(spec.descriptor_dim, N_SMALL)
        ret_1m, note_1m = time_retrieve(spec.descriptor_dim, N_LARGE)
        row = static_row(name, spec.descriptor_dim, spec.image_size, n_params)
        row.update({
            "encode_ms_per_query": round(encode_ms, 3),
            "retrieve_ms_per_query_N10k": round(ret_10k, 4),
            "retrieve_ms_per_query_N1M": round(ret_1m, 4),
            "gpu_name": gpu,
            "notes": (
                f"encode_batch={enc_bs}; images={img_src}; "
                f"retrieve_N10k={note_10k}; retrieve_N1M={note_1m}; "
                "retrieve=cpu_IndexFlatIP"
            ),
        })
        rows.append(row)
        print(
            f"COMPUTE {name} params_M={row['params_M']} "
            f"encode_ms={row['encode_ms_per_query']} "
            f"ret_10k={row['retrieve_ms_per_query_N10k']} "
            f"ret_1M={row['retrieve_ms_per_query_N1M']} ({note_1m})"
        )
    return rows
