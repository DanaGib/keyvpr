"""Training diagnostics for GeM runs: collapse, scale and gradient checks."""
import hashlib
from typing import Dict, Optional

import torch


def _mean_off_diagonal(vectors: torch.Tensor) -> torch.Tensor:
    """Mean cosine similarity between different rows of unit vectors."""
    sim = vectors @ vectors.T
    n = len(vectors)
    return (sim.sum() - sim.diagonal().sum()) / max(n * (n - 1), 1)


def batch_checksum(images: torch.Tensor) -> float:
    """Return a short hash of a training batch, to compare variants' inputs."""
    digest = hashlib.sha1(images.detach().float().cpu().numpy().tobytes()).hexdigest()
    return float(int(digest[:7], 16))


@torch.no_grad()
def token_stats(
    experiment: str,
    tokens: torch.Tensor,
    mask: torch.Tensor,
    projected: torch.Tensor,
    descriptors: torch.Tensor,
    images: torch.Tensor,
    cap: Optional[int],
) -> Dict[str, torch.Tensor]:
    """Summarize one training batch.

    Args:
        experiment: ``G1`` to ``G5``.
        tokens: Rows entering the linear layer ``[B, T, C]``.
        mask: Valid rows ``[B, T]``.
        projected: Linear outputs ``[B, T, 768]``.
        descriptors: Final unit descriptors ``[B, 768]``.
        images: The training images, for the checksum.
        cap: Keypoint cap, or None for G1.

    Returns:
        Scalar tensors keyed by W&B metric name.
    """
    counts = mask.sum(dim=1).float()
    valid = mask.unsqueeze(-1)
    rows = valid.expand_as(tokens).sum().clamp_min(1)
    active = ((projected > 0) & valid).any(dim=1)  # [B, 768] channels
    stats = {
        "train/valid_tokens": counts.mean(),
        "train/empty_images": (counts == 0).float().mean(),
        "train/active_channels": active.float().sum(dim=1).mean(),
        "train/dead_channels": (~active.any(dim=0)).float().sum(),
        "train/descriptor_similarity": _mean_off_diagonal(descriptors.float()),
        "train/descriptor_variance": descriptors.float().var(dim=0).mean(),
        "train/nonfinite": (~torch.isfinite(descriptors)).float().sum(),
        "train/batch_checksum": batch_checksum(images),
    }
    if cap is not None:
        stats["train/cap_saturated"] = (counts >= cap).float().mean()
    streams = {"dino": tokens[..., :768]}
    if experiment == "G3":
        streams["superpoint"] = tokens[..., 768:]
    elif experiment == "G4":
        streams = {"superpoint": tokens}
    for name, stream in streams.items():
        length = stream.norm(dim=-1)
        stats[f"train/{name}_row_length"] = (length * mask).sum() / counts.sum().clamp_min(1)
        stats[f"train/{name}_rms"] = ((stream ** 2 * valid).sum() / rows).sqrt()
    return stats


def gradient_stats(model) -> Dict[str, float]:
    """Return gradient norms of the trained head and of the frozen encoders."""
    head = [p.grad.norm() for p in model.projection.parameters() if p.grad is not None]
    stats = {
        "train/linear_grad_norm": float(torch.stack(head).norm()) if head else 0.0,
        "train/gem_p_grad": float(model.gem.p.grad) if model.gem.p.grad is not None else 0.0,
    }
    for name in ("backbone", "superpoint"):
        module = getattr(model, name)
        if module is not None:
            grads = [p.grad.norm() for p in module.parameters() if p.grad is not None]
            stats[f"train/{name}_grad_norm"] = float(torch.stack(grads).norm()) if grads else 0.0
    return stats
