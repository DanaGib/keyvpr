"""Load the frozen official SALAD DINOv2 backbone and aggregator."""
from pathlib import Path
from typing import Tuple

import torch

from models.aggregators.salad import SALAD
from models.backbones.dinov2 import FrozenDINOv2
from utils.checkpoint import infer_salad_dims, load_aggregator_weights, load_prefixed_weights

DEFAULT_CKPT = Path(__file__).resolve().parents[1] / "weights" / "dino_salad.ckpt"
BACKBONE = "dinov2_vitb14"


def _checkpoint_state(ckpt_path: Path) -> dict:
    """Return the Lightning state dict from the official SALAD checkpoint."""
    if not ckpt_path.exists():
        raise FileNotFoundError(
            f"Official SALAD checkpoint not found at {ckpt_path}. "
            "Run baselines/download_assets.sh first."
        )
    checkpoint = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    return checkpoint.get("state_dict", checkpoint)


def load_official_backbone(ckpt_path: Path = DEFAULT_CKPT) -> FrozenDINOv2:
    """Build frozen DINOv2 and copy the official SALAD backbone weights.

    Args:
        ckpt_path: Official ``dino_salad.ckpt`` path.

    Returns:
        Eval-mode frozen backbone that returns patches and CLS.
    """
    backbone = FrozenDINOv2(BACKBONE)
    load_prefixed_weights(backbone, str(ckpt_path), "backbone.")
    backbone.requires_grad_(False)
    return backbone.eval()


def load_official_head(ckpt_path: Path = DEFAULT_CKPT) -> SALAD:
    """Build the official SALAD aggregator and load its frozen weights.

    Args:
        ckpt_path: Official ``dino_salad.ckpt`` path.

    Returns:
        Eval-mode SALAD head without the distillation predictor.
    """
    dims = infer_salad_dims(_checkpoint_state(ckpt_path))
    head = SALAD(**dims, use_predictor_head=False)
    load_aggregator_weights(head, str(ckpt_path))
    head.requires_grad_(False)
    return head.eval()


def load_official_salad(
    ckpt_path: Path = DEFAULT_CKPT,
) -> Tuple[FrozenDINOv2, SALAD]:
    """Load the matched frozen official SALAD backbone and head.

    Args:
        ckpt_path: Official ``dino_salad.ckpt`` path.

    Returns:
        Frozen backbone and frozen aggregator.
    """
    return load_official_backbone(ckpt_path), load_official_head(ckpt_path)
