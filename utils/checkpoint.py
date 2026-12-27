"""Utilities for partial checkpoint loading."""
from typing import Dict, Mapping

import torch
import torch.nn as nn
from pathlib import Path


def infer_salad_dims(state_dict: Mapping[str, torch.Tensor], prefix: str = "aggregator.") -> Dict[str, int]:
    """Read the SALAD layout (d, m, l, g) from aggregator weight shapes.

    Args:
        state_dict: Model state dict containing ``<prefix>score.*`` etc.
        prefix: Key prefix of the SALAD module.

    Returns:
        Dict with ``num_channels``, ``num_clusters``, ``cluster_dim``, ``token_dim``.

    Raises:
        RuntimeError: If the expected SALAD keys are absent.
    """
    keys = {
        "num_channels": ("score.0.weight", 1),
        "num_clusters": ("score.3.weight", 0),
        "cluster_dim": ("cluster_features.3.weight", 0),
        "token_dim": ("token_features.2.weight", 0),
        "token_channels": ("token_features.0.weight", 1),
    }
    missing = [prefix + k for k, _ in keys.values() if prefix + k not in state_dict]
    if missing:
        raise RuntimeError(f"Not a SALAD state dict; missing keys: {missing}")
    return {name: int(state_dict[prefix + k].shape[d]) for name, (k, d) in keys.items()}


def load_aggregator_weights(aggregator: nn.Module, ckpt_path: str) -> None:
    """Load SALAD aggregator weights from a Lightning checkpoint in-place.

    Extracts all keys prefixed with ``aggregator.`` from the checkpoint state
    dict and loads them into *aggregator* with strict matching.  Use this to
    initialise the SALAD aggregator from a pretrained baseline checkpoint
    instead of random initialisation (Trial 4).

    Args:
        aggregator: The aggregator ``nn.Module`` to initialise.
        ckpt_path: Path to a Lightning ``.ckpt`` file that contains
            ``aggregator.*`` keys under ``state_dict``.

    Raises:
        FileNotFoundError: If *ckpt_path* does not exist on disk.
        RuntimeError: If the checkpoint contains no ``aggregator.*`` keys,
            or if the keys do not match the module's parameter names.
    """
    path = Path(ckpt_path)
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    checkpoint = torch.load(str(path), map_location="cpu")
    sd = checkpoint.get("state_dict", checkpoint)

    prefix = "aggregator."
    agg_sd = {k[len(prefix):]: v for k, v in sd.items() if k.startswith(prefix)}

    if not agg_sd:
        raise RuntimeError(
            f"No 'aggregator.*' keys found in checkpoint: {path}. "
            "Ensure the checkpoint was saved from a VPRModel that uses a SALAD aggregator."
        )

    agg_sd = {k: v for k, v in agg_sd.items() if not k.startswith("predictor_head.")}
    missing, unexpected = aggregator.load_state_dict(agg_sd, strict=False)
    missing = [k for k in missing if not k.startswith("predictor_head.")]
    if missing:
        raise RuntimeError(f"Missing keys when loading aggregator: {missing}")
    if unexpected:
        raise RuntimeError(f"Unexpected keys when loading aggregator: {unexpected}")

    print(f"Loaded aggregator weights from {path} ({len(agg_sd)} tensors)")


def load_prefixed_weights(module: nn.Module, ckpt_path: str, prefix: str) -> None:
    """Load a prefixed subset of a Lightning checkpoint into ``module``.

    Args:
        module: Destination module.
        ckpt_path: Lightning checkpoint path.
        prefix: Key prefix to strip, including the trailing dot.

    Raises:
        FileNotFoundError: If ``ckpt_path`` does not exist.
        RuntimeError: If no matching keys exist or loading is incomplete.
    """
    path = Path(ckpt_path)
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    checkpoint = torch.load(str(path), map_location="cpu", weights_only=False)
    state = checkpoint.get("state_dict", checkpoint)
    selected = {k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)}
    if not selected:
        raise RuntimeError(f"No '{prefix}*' keys found in checkpoint: {path}")
    missing, unexpected = module.load_state_dict(selected, strict=False)
    missing = [k for k in missing if not k.startswith("predictor_head.")]
    if missing:
        raise RuntimeError(f"Missing keys when loading {prefix}: {missing}")
    if unexpected:
        raise RuntimeError(f"Unexpected keys when loading {prefix}: {unexpected}")
    print(f"Loaded {prefix}* weights from {path} ({len(selected)} tensors)")
