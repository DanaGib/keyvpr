"""Registry of pretrained VPR baselines.

Model modules are imported lazily so that listing the registry does not pull
in torch.hub downloads, MixVPR weights, or the SelaVPR source tree.
"""
from dataclasses import dataclass
from typing import Callable, Dict, Tuple

import torch


@dataclass(frozen=True)
class BaselineSpec:
    """Everything the evaluation entry point needs for one pretrained model.

    Attributes:
        name: CLI identifier.
        build: Callable(device) returning an nn.Module in eval mode whose
            forward(images) yields the global descriptor. Two-stage models
            additionally expose forward_both(images) -> (local, global).
        image_size: Native (H, W) used by the authors at evaluation time.
        batch_size: Default inference batch size.
        descriptor_dim: Expected global descriptor width, asserted at runtime.
        two_stage: Whether the model exposes local features for re-ranking.
    """

    name: str
    build: Callable[[str], torch.nn.Module]
    image_size: Tuple[int, int]
    batch_size: int
    descriptor_dim: int
    two_stage: bool


def _build_cricavpr(device: str) -> torch.nn.Module:
    from baselines.cricavpr import load_cricavpr
    return load_cricavpr(device)


def _build_selavpr(device: str) -> torch.nn.Module:
    from baselines.selavpr import load_selavpr
    return load_selavpr(device)


def _build_salad(device: str) -> torch.nn.Module:
    from baselines.salad_pretrained import load_salad
    return load_salad(device)


def _build_mixvpr_512(device: str) -> torch.nn.Module:
    from baselines.mixvpr import load_mixvpr
    return load_mixvpr(512, device)


def _build_mixvpr_4096(device: str) -> torch.nn.Module:
    from baselines.mixvpr import load_mixvpr
    return load_mixvpr(4096, device)


def _spec(name, build, size, batch, dim, two_stage=False) -> BaselineSpec:
    """Shorthand constructor so each registry entry stays on one line."""
    return BaselineSpec(name, build, size, batch, dim, two_stage)


# CricaVPR batch size 16 is semantic: the cross-image encoder attends across
# the batch, so 16 (the authors' eval value) is required to match their numbers.
BASELINES: Dict[str, BaselineSpec] = {
    "cricavpr": _spec("cricavpr", _build_cricavpr, (224, 224), 16, 10752),
    "selavpr": _spec("selavpr", _build_selavpr, (224, 224), 32, 1024, True),
    "salad": _spec("salad", _build_salad, (322, 322), 32, 8448),
    "mixvpr_512": _spec("mixvpr_512", _build_mixvpr_512, (320, 320), 32, 512),
    "mixvpr_4096": _spec("mixvpr_4096", _build_mixvpr_4096, (320, 320), 32, 4096),
}


def get_baseline(name: str) -> BaselineSpec:
    """Look up a baseline by CLI name.

    Args:
        name: Registry key, e.g. ``"cricavpr"``.

    Returns:
        The matching BaselineSpec.

    Raises:
        ValueError: If the name is not registered.
    """
    try:
        return BASELINES[name]
    except KeyError:
        known = ", ".join(sorted(BASELINES))
        raise ValueError(f"Unknown baseline {name!r}. Available: {known}") from None
