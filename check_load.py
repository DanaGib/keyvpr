"""Helpers that verify named and two-folder dataset loading."""
from typing import Optional, Tuple

from dataloaders.dataset_roots import pitts30k_split
from evalkit.dataset_list import KNOWN_DATASETS
from evalkit.datasets import get_folder_dataset, get_val_dataset

UNLABELLED = {"MSLS_Test"}


def check_ground_truth(name: str, num_queries: int, ground_truth) -> None:
    """Fail when a labelled split has the wrong number of GT rows.

    Args:
        name: Dataset name from ``KNOWN_DATASETS``.
        num_queries: Number of query images.
        ground_truth: Per-query positives, or ``None`` for unlabelled splits.

    Raises:
        ValueError: If GT is missing, unexpected, or the wrong length.
    """
    if name in UNLABELLED:
        if ground_truth is not None:
            raise ValueError(f"{name} should have no public ground truth")
        return
    if ground_truth is None:
        raise ValueError(f"{name} is missing ground truth")
    if len(ground_truth) != num_queries:
        raise ValueError(
            f"{name} GT length {len(ground_truth)} != queries {num_queries}"
        )


def open_sample_images(dataset) -> None:
    """Open the first database image and the first query image.

    Args:
        dataset: Loaded VPR dataset with ``num_references``.

    Raises:
        IndexError: If the dataset has no database or query image.
    """
    if dataset.num_references < 1 or dataset.num_queries < 1:
        raise IndexError("Dataset must contain database and query images")
    dataset[0]
    dataset[dataset.num_references]


def check_named_datasets() -> Tuple[int, int]:
    """Load every named dataset, open samples, and check ground truth.

    Returns:
        Named ``pitts30k_test`` ``(num_references, num_queries)``.
    """
    pitts_counts: Optional[Tuple[int, int]] = None
    for name in KNOWN_DATASETS:
        dataset, n_ref, n_q, ground_truth = get_val_dataset(name)
        check_ground_truth(name, n_q, ground_truth)
        open_sample_images(dataset)
        gt_label = "none" if ground_truth is None else f"gt={len(ground_truth)}"
        print(f"{name:24} refs={n_ref:6} queries={n_q:6} {gt_label}")
        if name == "pitts30k_test":
            pitts_counts = (n_ref, n_q)
    if pitts_counts is None:
        raise ValueError("pitts30k_test was not loaded")
    return pitts_counts


def check_folder_pair(expected: Tuple[int, int]) -> None:
    """Load pitts30k test as two folders and match named counts.

    Args:
        expected: Named ``pitts30k_test`` reference and query counts.

    Raises:
        ValueError: If the folder pair counts differ from ``expected``.
    """
    db_dir, q_dir = pitts30k_split("test")
    dataset, n_ref, n_q, _ = get_folder_dataset(str(db_dir), str(q_dir))
    open_sample_images(dataset)
    if (n_ref, n_q) != expected:
        raise ValueError(
            f"folder pitts30k_test counts {(n_ref, n_q)} != named {expected}"
        )
    print(f"{'folder_eval':24} refs={n_ref:6} queries={n_q:6}")
