"""Loader for the official DINOv2-SALAD checkpoint (8448-d)."""
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CKPT = REPO_ROOT / "weights" / "dino_salad.ckpt"


def load_salad(device: str = "cuda", ckpt_path: str = None) -> torch.nn.Module:
    """Build official DINOv2-SALAD with the authors' GSV-Cities weights.

    Args:
        device: Torch device string to move the model to.
        ckpt_path: Optional override for the Lightning ``.ckpt`` path.

    Returns:
        Eval-mode SALAD model. ``forward(images)`` yields an 8448-d descriptor
        for 322x322 inputs.

    Raises:
        FileNotFoundError: If the checkpoint has not been downloaded.
    """
    from evalkit.salad_ckpt import load_salad_checkpoint as load_model

    path = Path(ckpt_path) if ckpt_path else DEFAULT_CKPT
    if not path.exists():
        raise FileNotFoundError(
            f"DINOv2 SALAD checkpoint not found at {path}. "
            "Run baselines/download_assets.sh first."
        )
    return load_model(str(path), device=device)
