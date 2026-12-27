"""Random G5 locations that do not depend on batching or other random draws."""
from typing import Optional, Tuple

import torch

_MEAN = (0.485, 0.456, 0.406)
_STD = (0.229, 0.224, 0.225)
_HASH_SALT = 0x9E3779B1


def pixel_seeds(images: torch.Tensor) -> torch.Tensor:
    """Return one seed per image from a hash of its 0-255 pixels.

    The pixels are recovered from the ImageNet-normalized tensor, so the seed
    depends only on the image content, not on batch size or order.
    """
    mean = images.new_tensor(_MEAN).view(1, 3, 1, 1)
    std = images.new_tensor(_STD).view(1, 3, 1, 1)
    pixels = ((images.float() * std + mean) * 255).round().clamp(0, 255).long()
    flat = pixels.reshape(pixels.shape[0], -1).cpu()
    seeds = []
    for row in flat:
        value = _HASH_SALT
        for start in range(0, row.numel(), 8192):  # chunk sums stay within int64
            chunk = row[start:start + 8192]
            value = (value * 1000003 + int(chunk.sum()) * 257 + int((chunk * chunk).sum()))
            value %= 2**31 - 1
        seeds.append(value)
    return torch.tensor(seeds, dtype=torch.int64)


def matched_random_points(
    mask: torch.Tensor,
    crop_hw: Tuple[int, int],
    border: int,
    generator: Optional[torch.Generator] = None,
    seeds: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Draw one uniform integer location per valid slot inside the crop.

    Args:
        mask: Valid slots ``[B, K]``. Invalid slots get ``(0, 0)``.
        crop_hw: SuperPoint crop ``(H, W)``.
        border: Margin that SuperPoint also excludes.
        generator: Training generator. Used when ``seeds`` is None.
        seeds: One evaluation seed per image.

    Returns:
        Locations ``[B, K, 2]`` as ``(x, y)``.
    """
    batch, slots = mask.shape
    crop_h, crop_w = crop_hw
    high_x, high_y = max(border + 1, crop_w - border), max(border + 1, crop_h - border)
    points = torch.zeros(batch, slots, 2, dtype=torch.int64)
    for b in range(batch):
        gen = generator
        if seeds is not None:
            gen = torch.Generator().manual_seed(int(seeds[b]))
        points[b, :, 0] = torch.randint(border, high_x, (slots,), generator=gen)
        points[b, :, 1] = torch.randint(border, high_y, (slots,), generator=gen)
    points = points.to(device=mask.device, dtype=torch.float32)
    return points * mask.unsqueeze(-1).to(points.dtype)
