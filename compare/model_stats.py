"""Parameter count, descriptor dim, and Nxd float32 database footprint."""
from typing import Dict, Tuple

import torch

from compare.constants import BACKBONES, BYTES_PER_F32, N_LARGE, N_SMALL


def param_count(model: torch.nn.Module) -> int:
    """Return the total number of parameters, including frozen weights.

    Args:
        model: Any ``nn.Module``.

    Returns:
        Parameter count as an integer.
    """
    return int(sum(p.numel() for p in model.parameters()))


def database_bytes(n: int, dim: int) -> int:
    """Float32 index size in bytes for ``n`` descriptors of width ``dim``.

    Args:
        n: Number of database images.
        dim: Descriptor dimension.

    Returns:
        ``n * dim * 4``.
    """
    return n * dim * BYTES_PER_F32


def bytes_to_mb(n_bytes: int) -> float:
    """Convert bytes to mebibytes (1024^2)."""
    return n_bytes / (1024 ** 2)


def bytes_to_gb(n_bytes: int) -> float:
    """Convert bytes to gibibytes (1024^3)."""
    return n_bytes / (1024 ** 3)


def static_row(
    name: str,
    dim: int,
    image_size: Tuple[int, int],
    n_params: int,
) -> Dict:
    """Build the size columns of one compute-CSV row.

    Args:
        name: Registry key.
        dim: Descriptor width.
        image_size: Native (H, W).
        n_params: Total parameter count.

    Returns:
        Dict with model, backbone, image_size, params_M, desc_dim, and Nxd sizes.
    """
    per_image = database_bytes(1, dim)
    return {
        "model": name,
        "backbone": BACKBONES.get(name, ""),
        "image_size": "x".join(str(s) for s in image_size),
        "params_M": round(n_params / 1e6, 3),
        "desc_dim": dim,
        "bytes_per_image_f32": per_image,
        "db_N10k_MB": round(bytes_to_mb(database_bytes(N_SMALL, dim)), 2),
        "db_N1M_GB": round(bytes_to_gb(database_bytes(N_LARGE, dim)), 2),
        "db_N10k_bytes": database_bytes(N_SMALL, dim),
        "db_N1M_bytes": database_bytes(N_LARGE, dim),
    }
