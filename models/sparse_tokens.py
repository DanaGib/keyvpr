"""Sparse token fusion, uniform controls, and Sinkhorn support padding."""
from typing import Optional, Tuple

import torch
import torch.nn.functional as F

from models.superpoint_ops import sample_dino

PATCH = 14
MIN_SINKHORN_TOKENS = 65
DESC_DIM = 256


def l2_rows(tokens: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """L2-normalize the last dimension, leaving near-zero rows at zero."""
    norms = tokens.norm(p=2, dim=-1, keepdim=True).clamp_min(eps)
    out = tokens / norms
    return torch.where(tokens.norm(p=2, dim=-1, keepdim=True) > eps, out, torch.zeros_like(out))


def fuse_context_and_local(
    context: torch.Tensor,
    local: torch.Tensor,
    mask: torch.Tensor,
    zero_local: bool,
) -> torch.Tensor:
    """Independently L2-normalize branches and concatenate to 1024-D rows."""
    context = l2_rows(context)
    local = torch.zeros_like(local) if zero_local else l2_rows(local)
    fused = torch.cat([context, local], dim=-1)
    return fused * mask.unsqueeze(-1).to(fused.dtype)


def patch_center_xy(height: int, width: int, device, dtype) -> torch.Tensor:
    """Return continuous patch-center coordinates ``[Hf*Wf, 2]`` as ``(x, y)``."""
    hf, wf = height // PATCH, width // PATCH
    ys = (torch.arange(hf, device=device, dtype=dtype) + 0.5) * PATCH
    xs = (torch.arange(wf, device=device, dtype=dtype) + 0.5) * PATCH
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
    return torch.stack([grid_x.reshape(-1), grid_y.reshape(-1)], dim=-1)


def supplement_to_min_tokens(
    tokens: torch.Tensor,
    mask: torch.Tensor,
    patch_feats: torch.Tensor,
    image_hw: Tuple[int, int],
    min_tokens: int = MIN_SINKHORN_TOKENS,
    keypoints: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fill short images with unused patch-center context and zero local channels.

    Args:
        tokens: Fused rows ``[B, K, 1024]``.
        mask: Valid mask ``[B, K]``.
        patch_feats: DINOv2 map ``[B, 768, Hf, Wf]``.
        image_hw: ``(H, W)`` of the DINO input.
        min_tokens: Minimum valid rows required by Sinkhorn.
        keypoints: Optional integer ``(x, y)`` used to skip occupied patches.

    Returns:
        Tokens, mask, and a boolean fallback flag per image.
    """
    batch, slots, dim = tokens.shape
    height, width = image_hw
    centers = patch_center_xy(height, width, tokens.device, tokens.dtype)
    need_cap = max(slots, min_tokens)
    if need_cap > slots:
        pad = need_cap - slots
        tokens = torch.cat([tokens, tokens.new_zeros(batch, pad, dim)], dim=1)
        mask = torch.cat([mask, mask.new_zeros(batch, pad)], dim=1)
        slots = need_cap
    fallback = mask.sum(dim=-1) < min_tokens
    if not bool(fallback.any()):
        return tokens, mask, fallback
    tokens = tokens.clone()
    mask = mask.clone()
    for b in range(batch):
        valid_n = int(mask[b].sum().item())
        if valid_n >= min_tokens:
            continue
        free = (~mask[b]).nonzero(as_tuple=False).squeeze(1)
        take = min_tokens - valid_n
        pool = centers
        if keypoints is not None:
            pool = unused_patch_centers(
                keypoints[b], mask[b, : keypoints.shape[1]], height, width
            )
        chosen = pool[:take]
        if chosen.shape[0] < take:
            source = chosen if chosen.shape[0] > 0 else centers
            reps = (take + source.shape[0] - 1) // source.shape[0]
            chosen = source.repeat(reps, 1)[:take]
        sampled = sample_dino(
            patch_feats[b : b + 1],
            chosen.unsqueeze(0),
            height,
            width,
            pixel_centers=False,
        )[0]
        local_dim = dim - sampled.shape[-1]
        filler = torch.cat(
            [l2_rows(sampled), sampled.new_zeros(take, local_dim)], dim=-1
        )
        tokens[b, free[:take]] = filler
        mask[b, free[:take]] = True
    return tokens, mask, fallback


def unused_patch_centers(
    keypoints: torch.Tensor,
    mask: torch.Tensor,
    height: int,
    width: int,
) -> torch.Tensor:
    """Return patch-center coordinates whose cells have no valid keypoint."""
    centers = patch_center_xy(height, width, keypoints.device, keypoints.dtype)
    wf = width // PATCH
    used = torch.zeros(centers.shape[0], dtype=torch.bool, device=keypoints.device)
    valid = keypoints[mask]
    if valid.numel() > 0:
        px = (valid[:, 0].long().clamp(0, width - 1) // PATCH)
        py = (valid[:, 1].long().clamp(0, height - 1) // PATCH)
        used[py * wf + px] = True
    unused = centers[~used]
    if unused.shape[0] == 0:
        return centers
    return unused


def uniform_keypoints(
    mask: torch.Tensor,
    crop_hw: Tuple[int, int],
    border: int,
    generator: Optional[torch.Generator] = None,
    seeds: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Draw ``K`` integer locations per image inside the SuperPoint valid region."""
    batch, slots = mask.shape
    crop_h, crop_w = crop_hw
    low_x, high_x = border, max(border + 1, crop_w - border)
    low_y, high_y = border, max(border + 1, crop_h - border)
    xs = torch.empty(batch, slots, dtype=torch.int64)
    ys = torch.empty(batch, slots, dtype=torch.int64)
    for b in range(batch):
        gen = generator
        if seeds is not None:
            gen = torch.Generator(device="cpu")
            gen.manual_seed(int(seeds[b].item()))
        xs[b] = torch.randint(low_x, high_x, (slots,), generator=gen)
        ys[b] = torch.randint(low_y, high_y, (slots,), generator=gen)
    xy = torch.stack([xs, ys], dim=-1).to(device=mask.device, dtype=torch.float32)
    return xy * mask.unsqueeze(-1).to(xy.dtype)
