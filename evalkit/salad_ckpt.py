"""Load a SALAD Lightning checkpoint for inference."""
import torch
from omegaconf import OmegaConf

from utils.checkpoint import infer_salad_dims
from vpr_model import VPRModel

_SKIP_PREFIXES = ("depth_teacher.", "alignment_mlp.", "aggregator.predictor_head.")


def load_salad_checkpoint(ckpt_path: str, device: str = "cuda") -> torch.nn.Module:
    """Load SALAD weights and return an eval-mode module.

    Args:
        ckpt_path: Lightning ``.ckpt`` or a raw state dict.
        device: Torch device string.

    Returns:
        ``VPRModel`` in eval mode on ``device``.
    """
    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state = checkpoint.get("state_dict", checkpoint)
    cfg = OmegaConf.create({
        "model": {
            "type": "salad_baseline",
            "backbone": {
                "arch": "dinov2_vitb14",
                "num_trainable_blocks": 4,
                "return_token": True,
                "norm_layer": True,
            },
            "aggregator": {**infer_salad_dims(state), "use_predictor_head": False},
        },
        "loss": {
            "vpr_loss": "MultiSimilarityLoss",
            "miner": "MultiSimilarityMiner",
            "miner_margin": 0.1,
        },
        "training": {"faiss_gpu": False, "log_interval": 1000},
    })
    model = VPRModel(cfg)
    cleaned = {k: v for k, v in state.items() if not k.startswith(_SKIP_PREFIXES)}
    model.load_state_dict(cleaned, strict=True)
    return model.eval().to(device)
