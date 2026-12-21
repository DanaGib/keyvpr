"""Chosen-model checks for eval_all."""
from typing import Optional, Sequence

MODEL_NAMES = ("cricavpr", "mixvpr_4096", "mixvpr_512", "salad", "selavpr")


def parse_models(names: Sequence[str]) -> list:
    """Return the requested models after rejecting unknown or repeated names.

    Args:
        names: Values passed to ``--models``.

    Returns:
        The same names in the requested order.

    Raises:
        ValueError: If a name is unknown or repeated.
    """
    unknown = [name for name in names if name not in MODEL_NAMES]
    if unknown:
        known = ", ".join(MODEL_NAMES)
        raise ValueError(f"Unknown model(s): {unknown}. Choose from: {known}")
    if len(names) != len(set(names)):
        raise ValueError(f"Repeated model in {list(names)}")
    return list(names)


def require_salad_ckpt(models: Sequence[str], ckpt: Optional[str]) -> None:
    """Require a checkpoint path when SALAD is one of the models.

    Args:
        models: Parsed model names.
        ckpt: Optional ``--ckpt`` path.

    Raises:
        ValueError: If salad is selected and ``ckpt`` is missing.
    """
    if "salad" in models and not ckpt:
        raise ValueError("salad requires --ckpt")
