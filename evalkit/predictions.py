"""Save retrieval predictions when a dataset has no ground truth."""
from pathlib import Path

import torch

from utils.extraction import extract_descriptors
from utils.validation import get_validation_recalls


def predictions_row(model, dataset, dataset_name, args, cache_dir, device) -> dict:
    """Encode a dataset and store top-20 prediction indices.

    Args:
        model: Eval-mode descriptor model.
        dataset: Dataset whose ``ground_truth`` is None.
        dataset_name: Name used in the prediction filename.
        args: Namespace with batch size, workers, and ``run_name``.
        cache_dir: Descriptor cache directory for this model and dataset.
        device: Torch device.

    Returns:
        A recall row with empty R@k cells.
    """
    db_desc, q_desc, _, _ = extract_descriptors(
        model, device, dataset, args, cache_dir, {},
    )
    preds = get_validation_recalls(
        r_list=torch.from_numpy(db_desc),
        q_list=torch.from_numpy(q_desc),
        k_values=[20],
        gt=[],
        print_results=False,
        dataset_name=dataset_name,
        testing=True,
    )
    out_dir = Path("results/predictions")
    out_dir.mkdir(parents=True, exist_ok=True)
    if hasattr(dataset, "save_predictions"):
        dataset.save_predictions(preds, str(out_dir / f"{args.run_name}_{dataset_name}.txt"))
    return {f"R@{k}": "" for k in (1, 5, 10, 20)}
