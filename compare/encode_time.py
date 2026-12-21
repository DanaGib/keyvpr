"""CUDA-synced per-query encoding latency at a model's native image size."""
import time
from typing import Tuple

import torch

WARMUP_BATCHES = 8
TIMED_BATCHES = 32


def _sync(device: torch.device) -> None:
    """Block until queued CUDA kernels finish; no-op on CPU."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def random_images(
    n: int, image_size: Tuple[int, int], device: torch.device
) -> torch.Tensor:
    """Allocate ``n`` dummy RGB tensors at ``image_size``."""
    return torch.randn(n, 3, image_size[0], image_size[1], device=device)


def load_bench_images(
    image_size: Tuple[int, int], n: int, device: torch.device
) -> Tuple[torch.Tensor, str]:
    """Load Pitts30k-test queries, falling back to random tensors.

    Args:
        image_size: Native (H, W) for this model.
        n: Number of images requested.
        device: Target device.

    Returns:
        ``(tensor, source_note)`` where source_note is ``pitts30k_test`` or
        ``random``.
    """
    try:
        from evalkit.datasets import get_val_dataset

        dataset, num_db, _, _ = get_val_dataset("pitts30k_test", image_size)
        end = min(num_db + n, len(dataset))
        tensors = [dataset[i][0] for i in range(num_db, end)]
        if len(tensors) >= n:
            return torch.stack(tensors[:n]).to(device), "pitts30k_test"
    except (FileNotFoundError, OSError, RuntimeError, ValueError):
        pass
    return random_images(n, image_size, device), "random"


def time_encode(
    model: torch.nn.Module,
    images: torch.Tensor,
    batch_size: int,
    device: torch.device,
) -> float:
    """Return mean milliseconds per image at ``batch_size``.

    Args:
        model: Eval-mode descriptor model.
        images: ``(N, 3, H, W)`` already on ``device``. ``N`` must cover
            warmup plus timed batches of ``batch_size``.
        batch_size: Images per forward. CricaVPR must use 16.
        device: CUDA or CPU device.

    Returns:
        Mean ms/image over the timed batches.

    Raises:
        RuntimeError: If ``images`` is too short for one timed batch.
    """
    use_amp = device.type == "cuda"
    n = images.shape[0]
    warmup_end = min(WARMUP_BATCHES * batch_size, n)
    model.eval()
    with torch.inference_mode():
        with torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
            for start in range(0, warmup_end, batch_size):
                model(images[start : start + batch_size])
            _sync(device)
            seen = 0
            t0 = time.perf_counter()
            for start in range(warmup_end, n, batch_size):
                batch = images[start : start + batch_size]
                if batch.shape[0] < batch_size:
                    break
                model(batch)
                seen += batch_size
            _sync(device)
    if seen == 0:
        raise RuntimeError("No full batches left to time after warmup")
    return (time.perf_counter() - t0) / seen * 1000.0
