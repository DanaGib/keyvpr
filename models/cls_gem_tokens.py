"""Build descriptors that use the DINOv2 CLS token in different places.

Interpretation of CLS before GeM (P1.2):

- ``MaskedGeM`` divides by the number of valid tokens, so the nominal CLS
  contribution is ``1 / (n + 1)``, where ``n`` is the number of valid keypoints
  in that image. The keypoint cap only limits ``n``. The actual influence also
  depends on activation magnitudes, because the GeM exponent is 3.
- ``MaskedGeM`` clamps every value below 1e-6, which removes negative CLS
  values. CLS-only (P1.1) and CLS after GeM (T1_cls, T2_cls) keep them.
"""
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def unit(features: torch.Tensor) -> torch.Tensor:
    """L2-normalize each row in float32."""
    return F.normalize(features.float(), p=2, dim=-1)


def append_cls(
    rows: torch.Tensor, mask: torch.Tensor, cls: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Append CLS once as the last token and mark it valid.

    Args:
        rows: Padded token rows ``[B, K, C]``.
        mask: Valid-token mask ``[B, K]``.
        cls: CLS token ``[B, C]`` at its native scale.

    Returns:
        Tokens ``[B, K + 1, C]`` and mask ``[B, K + 1]``. The first ``K``
        entries are unchanged.
    """
    if rows.dim() != 3 or mask.shape != rows.shape[:2]:
        raise ValueError(f"Bad rows {tuple(rows.shape)} or mask {tuple(mask.shape)}")
    if cls.shape != (rows.shape[0], rows.shape[2]):
        raise ValueError(f"CLS {tuple(cls.shape)} does not fit {tuple(rows.shape)}")
    tokens = torch.cat([rows, cls.to(rows.dtype).unsqueeze(1)], dim=1)
    valid = mask.new_ones((mask.shape[0], 1))
    return tokens, torch.cat([mask, valid], dim=1)


def pool_descriptor(
    mode: str,
    gem: nn.Module,
    rows: torch.Tensor,
    mask: torch.Tensor,
    cls: torch.Tensor,
) -> torch.Tensor:
    """Pool tokens and return unit descriptors.

    Args:
        mode: ``none`` for plain GeM, ``before`` to pool CLS with the tokens,
            or ``after`` to concatenate raw CLS to the raw GeM output.
        gem: ``MaskedGeM`` layer.
        rows: Token rows ``[B, K, C]``.
        mask: Valid-token mask ``[B, K]``.
        cls: CLS token ``[B, C]``.

    Returns:
        Descriptors ``[B, C]``, or ``[B, 2C]`` for ``after``.
    """
    if mode == "before":
        rows, mask = append_cls(rows, mask, cls)
    pooled = gem(rows, mask)
    if mode == "after":
        # Same definition as OfficialGeM: one joint L2, no per-part L2.
        pooled = torch.cat([pooled, cls.float()], dim=-1)
    elif mode not in ("none", "before"):
        raise ValueError(f"Unknown pooling mode {mode!r}")
    return F.normalize(pooled, p=2, dim=-1)
