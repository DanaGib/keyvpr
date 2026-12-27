"""Shared fixtures for the GeM tests."""
from pathlib import Path

import torch

from models.superpoint import SuperPointFrontend
from utils.model_factory import build_model, load_config

CONFIGS = {p.name[:2].upper(): str(p) for p in Path("configs/gem").glob("*.yaml")}
UNIT = ("model.fusion.dino_l2=true", "model.fusion.sp_scale=1.0")


def blocky_images(count: int, seed: int = 0) -> torch.Tensor:
    """Return blocky images. SuperPoint finds almost no keypoints in noise."""
    torch.manual_seed(seed)
    return torch.randn(count, 3, 10, 10).repeat_interleave(7, 2).repeat_interleave(7, 3)


def gem_model(experiment: str, *overrides):
    """Build one experiment from its YAML, with the given overrides."""
    torch.manual_seed(0)
    return build_model(load_config("config.yaml", CONFIGS[experiment], list(overrides)))


def fake_frontend(valid=(4, 2), slots: int = 6) -> SuperPointFrontend:
    """Return a detector with fixed keypoints and the given valid counts."""
    def detect(gray):
        torch.manual_seed(1)
        batch = gray.shape[0]
        keypoints = torch.randint(4, 60, (batch, slots, 2)).float()
        mask = torch.arange(slots).expand(batch, slots) < torch.tensor(valid)[:batch, None]
        desc = torch.randn(batch, slots, 256)
        return keypoints * mask[..., None], desc * mask[..., None], mask
    return SuperPointFrontend(load_weights=False, detector=detect)
