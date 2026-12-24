"""Forward helpers for frozen S1-S4 SALAD experiments."""
from typing import Optional, Tuple

import torch

from models.sparse_tokens import (
    fuse_context_and_local,
    supplement_to_min_tokens,
    uniform_keypoints,
)
from models.superpoint_ops import sample_dino


def dense_retrain_descriptor(model, images: torch.Tensor) -> torch.Tensor:
    """S1: frozen dense patch tokens, optional projection, copied SALAD head."""
    patch, cls = model.backbone(images)
    if model.projection is not None:
        patch = model.projection(patch)
    return model.aggregator((patch, cls))


def sparse_descriptor(model, images: torch.Tensor) -> torch.Tensor:
    """S2-S4: sample context, fuse local channels, project, sparse SALAD."""
    patch, cls = model.backbone(images)
    keypoints, descriptors, mask, crop_hw = model.superpoint.detect(images)
    experiment = str(model.cfg.model.get("experiment", "S4")).upper()
    if experiment == "S2":
        keypoints = uniform_keypoints(
            mask, crop_hw, int(model.superpoint.border),
            seeds=None if model.training else _eval_seeds(images),
        )
    context = sample_dino(
        patch, keypoints, images.shape[-2], images.shape[-1], pixel_centers=True
    )
    zero_local = experiment in ("S2", "S3")
    tokens = fuse_context_and_local(context, descriptors, mask, zero_local)
    tokens, mask, fallback = supplement_to_min_tokens(
        tokens, mask, patch, (images.shape[-2], images.shape[-1]),
        min_tokens=int(model.aggregator.num_clusters) + 1,
        keypoints=keypoints,
    )
    model.last_fallback_rate = float(fallback.float().mean().item())
    projected = model.projection(tokens)
    projected = projected * mask.unsqueeze(-1).to(projected.dtype)
    return model.aggregator.forward_sparse(projected, mask, cls)


def _eval_seeds(images: torch.Tensor) -> torch.Tensor:
    """Return one deterministic seed per image from a coarse pixel checksum."""
    flat = images.detach().float().reshape(images.shape[0], -1)
    step = max(flat.shape[1] // 32, 1)
    checksum = flat[:, ::step].sum(dim=-1)
    return (checksum * 1000).to(torch.int64).abs() % (2**31 - 1)
