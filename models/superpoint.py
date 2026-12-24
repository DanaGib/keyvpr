"""Frozen SuperPoint detector returning integer keypoints and descriptors."""
from pathlib import Path
from typing import Optional, Tuple
from urllib.request import urlretrieve

import torch
import torch.nn as nn

from models.superpoint_net import DESC_DIM, SuperPointNet
from models.superpoint_ops import sample_descriptors, simple_nms

WEIGHTS_URL = (
    "https://github.com/magicleap/SuperPointPretrainedNetwork/"
    "raw/master/superpoint_v1.pth"
)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def ensure_weights(path: Path) -> Path:
    """Download SuperPoint weights when ``path`` is missing."""
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    urlretrieve(WEIGHTS_URL, path)
    return path


def superpoint_gray(images: torch.Tensor) -> Tuple[torch.Tensor, Tuple[int, int]]:
    """Undo ImageNet normalization, convert to gray, crop to a multiple of 8."""
    mean = images.new_tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    std = images.new_tensor(IMAGENET_STD).view(1, 3, 1, 1)
    rgb = (images.float() * std + mean).clamp(0, 1)
    gray = 0.299 * rgb[:, 0:1] + 0.587 * rgb[:, 1:2] + 0.114 * rgb[:, 2:3]
    h, w = gray.shape[-2:]
    h8, w8 = (h // 8) * 8, (w // 8) * 8
    return gray[..., :h8, :w8], (h8, w8)


def _dense_scores(semi: torch.Tensor) -> torch.Tensor:
    """Softmax the 65 detector channels and drop the dustbin."""
    scores = torch.softmax(semi, dim=1)[:, :-1]
    b, _, h, w = scores.shape
    scores = scores.permute(0, 2, 3, 1).reshape(b, h, w, 8, 8)
    return scores.permute(0, 1, 3, 2, 4).reshape(b, h * 8, w * 8)


def zero_border(scores: torch.Tensor, border: int) -> torch.Tensor:
    """Zero scores inside the border margin."""
    if border <= 0:
        return scores
    scores = scores.clone()
    scores[:, :border] = 0
    scores[:, -border:] = 0
    scores[:, :, :border] = 0
    scores[:, :, -border:] = 0
    return scores


def _topk_keypoints(scores: torch.Tensor, k: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return the top ``k`` locations as integer ``(x, y)`` and their scores."""
    b, h, w = scores.shape
    k = min(k, h * w)
    top_scores, index = torch.topk(scores.reshape(b, -1), k, dim=1)
    keypoints = torch.stack([index % w, index // w], dim=-1).float()
    return keypoints, top_scores


class SuperPointFrontend(nn.Module):
    """Detect padded SuperPoint keypoints on ImageNet-normalized images."""

    def __init__(
        self,
        weights_path: str = "weights/superpoint_v1.pth",
        max_keypoints: int = 512,
        nms_radius: int = 4,
        score_threshold: float = 0.005,
        border: int = 4,
        load_weights: bool = True,
        detector: Optional[nn.Module] = None,
        **_unused,
    ) -> None:
        super().__init__()
        self.max_keypoints = int(max_keypoints)
        self.nms_radius = int(nms_radius)
        self.score_threshold = float(score_threshold)
        self.border = int(border)
        self.detector = detector
        self.net = None if detector is not None else SuperPointNet()
        if self.net is not None and load_weights:
            ckpt = ensure_weights(Path(weights_path))
            self.net.load_state_dict(
                torch.load(str(ckpt), map_location="cpu", weights_only=True)
            )
        self.requires_grad_(False)
        self.eval()

    def train(self, mode: bool = True) -> "SuperPointFrontend":
        """Stay in eval mode so SuperPoint batch statistics cannot drift."""
        return super().train(False)

    @torch.no_grad()
    def detect(
        self, images: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Tuple[int, int]]:
        """Detect padded keypoints on the SuperPoint crop of ``images``."""
        gray, crop_hw = superpoint_gray(images)
        if self.detector is not None:
            keypoints, descriptors, mask = self.detector(gray)
            return keypoints, descriptors, mask, crop_hw
        semi, coarse = self.net(gray.float())
        scores = simple_nms(_dense_scores(semi), self.nms_radius)
        scores = zero_border(scores, self.border)
        keypoints, top_scores = _topk_keypoints(scores, self.max_keypoints)
        mask = top_scores > self.score_threshold
        descriptors = sample_descriptors(keypoints, coarse)
        descriptors = descriptors * mask.unsqueeze(-1).to(descriptors.dtype)
        keypoints = keypoints * mask.unsqueeze(-1).to(keypoints.dtype)
        return keypoints, descriptors, mask, crop_hw
