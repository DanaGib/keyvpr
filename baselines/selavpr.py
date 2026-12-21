"""Loader for the pretrained SelaVPR model (ICLR 2024).

https://github.com/Lu-Feng/SelaVPR

Not published on torch.hub, so its source tree and checkpoint are fetched by
baselines/download_assets.sh before this module can be used.
"""
from argparse import Namespace
from pathlib import Path
from typing import Dict, Tuple

import torch
from torch import nn

from baselines.isolated_import import import_from

REPO_ROOT = Path(__file__).resolve().parents[1]
SELAVPR_SRC = REPO_ROOT / "third_party" / "SelaVPR"
DEFAULT_CKPT = REPO_ROOT / "weights" / "SelaVPR_msls.pth"


def strip_data_parallel_prefix(state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """Drop the leading 'module.' that DataParallel adds to checkpoint keys.

    Keys without the prefix pass through unchanged, so this is safe to apply to
    checkpoints saved either way.
    """
    prefix = "module."
    return {
        (key[len(prefix):] if key.startswith(prefix) else key): value
        for key, value in state_dict.items()
    }


class SelaVPRModel(nn.Module):
    """Adapter giving SelaVPR's two outputs a uniform interface.

    forward() returns only the global descriptor so the model works with the
    shared extraction path; forward_both() adds the local features for re-ranking.
    """

    def __init__(self, net: nn.Module) -> None:
        super().__init__()
        self.net = net

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.net(images)[1]

    def forward_both(self, images: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return (local_features, global_descriptor)."""
        return self.net(images)


def load_selavpr(device: str = "cuda", ckpt_path: str = None) -> SelaVPRModel:
    """Build SelaVPR with the authors' MSLS-finetuned weights.

    Returns an eval-mode model producing a 1024-dim global descriptor and
    61x61x128 local features for 224x224 inputs.

    Raises:
        FileNotFoundError: If the source tree or checkpoint is missing.
    """
    ckpt_path = Path(ckpt_path) if ckpt_path else DEFAULT_CKPT
    for path, hint in ((SELAVPR_SRC, "source"), (ckpt_path, "checkpoint")):
        if not path.exists():
            raise FileNotFoundError(
                f"SelaVPR {hint} not found at {path}. "
                "Run baselines/download_assets.sh first."
            )
    network = import_from(SELAVPR_SRC, "network")
    # get_backbone() asserts one of foundation_model_path/resume is set;
    # 'resume' makes it skip DINOv2 pretrain weights, which we supply in full.
    args = Namespace(registers=False, foundation_model_path=None,
                     resume=str(ckpt_path), features_dim=1024)
    net = network.GeoLocalizationNet(args)

    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state_dict = strip_data_parallel_prefix(checkpoint.get("model_state_dict", checkpoint))
    net.load_state_dict(state_dict, strict=True)
    return SelaVPRModel(net).eval().to(device)
