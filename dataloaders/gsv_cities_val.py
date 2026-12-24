"""Build training-time validation datasets from the evaluation registry."""
from typing import List, Sequence

from evalkit.builders import build_dataset

_ALIASES = {
    "msls_val": "msls",
    "pitts30k_val": "pitts30k_val",
    "pitts30k_test": "pitts30k_test",
}


def load_val_datasets(val_set_names: Sequence[str], transform) -> List:
    """Return registry datasets for the requested training monitors.

    Args:
        val_set_names: Names such as ``pitts30k_val`` or ``msls_val``.
        transform: Validation image transform.

    Returns:
        Dataset instances in the same order as ``val_set_names``.

    Raises:
        NotImplementedError: If a name is not a known validation split.
    """
    datasets = []
    for name in val_set_names:
        key = _ALIASES.get(name.lower(), name.lower())
        try:
            datasets.append(build_dataset(key, transform, None, None))
        except ValueError as exc:
            raise NotImplementedError(
                f"Validation set {name} does not exist or has not been implemented yet"
            ) from exc
    return datasets
