"""Build a validation dataset and report its reference and query split."""
from typing import Optional, Tuple

import torchvision.transforms as T

from evalkit.builders import build_dataset
from evalkit.dataset_list import KNOWN_DATASETS

_MEAN = [0.485, 0.456, 0.406]
_STD = [0.229, 0.224, 0.225]


def input_transform(image_size=None):
    """ImageNet normalisation, with an optional bilinear resize.

    Args:
        image_size: Optional ``(H, W)``. None keeps each image's loaded size.

    Returns:
        A torchvision ``Compose`` transform.
    """
    steps = []
    if image_size:
        steps.append(T.Resize(image_size, interpolation=T.InterpolationMode.BILINEAR))
    steps.extend([T.ToTensor(), T.Normalize(mean=_MEAN, std=_STD)])
    return T.Compose(steps)


def get_val_dataset(
    dataset_name: str,
    image_size=None,
    baidu_threshold: Optional[float] = None,
    baidu_original_threshold: Optional[float] = None,
) -> Tuple:
    """Build one validation dataset.

    Args:
        dataset_name: A key from ``KNOWN_DATASETS``.
        image_size: Optional ``(H, W)`` passed to the transform.
        baidu_threshold: Positive-match radius in metres for the Berton split.
        baidu_original_threshold: Positive-match radius for the official IDL split.

    Returns:
        Tuple of ``(dataset, num_references, num_queries, ground_truth)``.

    Raises:
        ValueError: If ``dataset_name`` is not known.
    """
    if dataset_name not in KNOWN_DATASETS:
        raise ValueError(f"Unknown dataset: {dataset_name}")
    dataset = build_dataset(
        dataset_name.lower(),
        input_transform(image_size),
        baidu_threshold,
        baidu_original_threshold,
    )
    return dataset, dataset.num_references, dataset.num_queries, dataset.ground_truth
