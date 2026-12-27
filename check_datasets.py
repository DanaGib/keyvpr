"""Smoke-check dataset loading and pretrained SALAD encoding.

    XFORMERS_DISABLED=1 ./env/bin/python check_datasets.py
"""
from pathlib import Path

import torch

from check_load import check_folder_pair, check_named_datasets
from evalkit.datasets import get_val_dataset
from evalkit.salad_ckpt import load_salad_checkpoint

FRAGILE = ("SPED", "Nordland", "MSLS", "pitts30k_test", "amstertime")
SALAD_SIZE = (322, 322)
SAMPLE_N = 8
CKPT = Path("weights/dino_salad.ckpt")


def encode_samples(model, dataset, device: str, count: int = SAMPLE_N) -> torch.Tensor:
    """Encode the first database and query images from one dataset.

    Args:
        model: Eval-mode SALAD module.
        dataset: Dataset already resized to ``SALAD_SIZE``.
        device: Torch device string.
        count: Number of database and query images to encode.

    Returns:
        Descriptor batch for the sampled images.
    """
    n_db = min(count, dataset.num_references)
    n_q = min(count, dataset.num_queries)
    images = [dataset[i][0] for i in range(n_db)]
    images.extend(dataset[dataset.num_references + i][0] for i in range(n_q))
    batch = torch.stack(images).to(device)
    with torch.no_grad():
        return model(batch)


def check_inference(device: str) -> None:
    """Encode sample images from previously fragile datasets.

    Args:
        device: Torch device string.

    Raises:
        FileNotFoundError: If the pretrained checkpoint is missing.
        ValueError: If descriptors are empty or non-finite.
    """
    if not CKPT.is_file():
        raise FileNotFoundError(f"SALAD checkpoint not found: {CKPT}")
    model = load_salad_checkpoint(str(CKPT), device)
    for name in FRAGILE:
        dataset, _, _, _ = get_val_dataset(name, SALAD_SIZE)
        descriptors = encode_samples(model, dataset, device)
        if descriptors.numel() == 0 or not torch.isfinite(descriptors).all():
            raise ValueError(f"{name} produced empty or non-finite descriptors")
        print(f"{name:24} encoded {tuple(descriptors.shape)}")


def main() -> None:
    """Load every dataset, then run a short pretrained SALAD encode."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    pitts_counts = check_named_datasets()
    check_folder_pair(pitts_counts)
    check_inference(device)
    print("OK")


if __name__ == "__main__":
    main()
