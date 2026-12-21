"""Loader for official ResNet50 MixVPR checkpoints (512-d and 4096-d)."""
from pathlib import Path
from typing import Dict, Tuple

import torch
from torch import nn

from models.aggregators.mixvpr import MixVPR
from models.backbones.resnet import ResNet

REPO_ROOT = Path(__file__).resolve().parents[1]
# dim -> (checkpoint path, MixVPR out_channels, MixVPR out_rows)
WEIGHTS: Dict[int, Tuple[Path, int, int]] = {
    512: (REPO_ROOT / "weights" / "mixvpr_512.ckpt", 256, 2),
    4096: (REPO_ROOT / "weights" / "mixvpr_4096.ckpt", 1024, 4),
}


class MixVPRModel(nn.Module):
    """ResNet50 with layer4 cropped, followed by the MixVPR aggregator."""

    def __init__(self, out_channels: int, out_rows: int) -> None:
        super().__init__()
        self.backbone = ResNet(
            model_name="resnet50", pretrained=False, layers_to_crop=[4]
        )
        self.aggregator = MixVPR(
            in_channels=1024,
            in_h=20,
            in_w=20,
            out_channels=out_channels,
            mix_depth=4,
            mlp_ratio=1,
            out_rows=out_rows,
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Return an L2-normalised global descriptor per image.

        Args:
            images: Mini-batch of shape ``(B, 3, 320, 320)``.

        Returns:
            Unit-normalised descriptors of shape ``(B, out_channels * out_rows)``.
        """
        return self.aggregator(self.backbone(images))


def extract_mixvpr_state_dict(ckpt: Dict) -> Dict[str, torch.Tensor]:
    """Keep backbone/aggregator tensors from a raw or Lightning checkpoint."""
    raw = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
    kept: Dict[str, torch.Tensor] = {}
    for key, value in raw.items():
        if key.startswith("module."):
            key = key[len("module."):]
        if key.startswith(("backbone.", "aggregator.")):
            kept[key] = value
    return kept


def load_mixvpr(dim: int, device: str = "cuda") -> MixVPRModel:
    """Build MixVPR with the authors' GSV-Cities weights.

    Args:
        dim: Descriptor width, ``512`` or ``4096``.
        device: Torch device string to move the model to.

    Returns:
        Eval-mode MixVPRModel.

    Raises:
        ValueError: If ``dim`` is not a supported MixVPR width.
        FileNotFoundError: If the checkpoint has not been downloaded.
    """
    if dim not in WEIGHTS:
        raise ValueError(f"MixVPR dim must be 512 or 4096, got {dim}")
    path, out_channels, out_rows = WEIGHTS[dim]
    if not path.exists():
        raise FileNotFoundError(
            f"MixVPR-{dim} checkpoint not found at {path}. "
            "Run baselines/download_assets.sh first."
        )
    model = MixVPRModel(out_channels, out_rows)
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(extract_mixvpr_state_dict(ckpt), strict=True)
    return model.eval().to(device)
