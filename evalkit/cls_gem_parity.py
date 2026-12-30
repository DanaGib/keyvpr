"""Check that P1 baselines equal the existing models on identical weights."""
from typing import List, Optional, Tuple

import torch
import torch.nn as nn

from models import frozen_official_runs, reace_gem
from models.cls_gem import ClsGeM
from models.cls_gem_runs import RUNS, Run
from models.frozen_official_gem import OfficialGeM


class CheckError(RuntimeError):
    """A sanity check failed."""


def require(condition: bool, message: str) -> None:
    """Raise ``CheckError`` unless ``condition`` holds."""
    if not condition:
        raise CheckError(message)


def reference_model(
    run: Run, dino: nn.Module, superpoint: nn.Module
) -> Optional[nn.Module]:
    """Build the existing model that defines ``run``, if there is one.

    ``OfficialGeM`` receives the given backbone. No SALAD weights are loaded.
    """
    trial = "T2" if run.sampled else "T1"
    if run.mode == "after":
        old = frozen_official_runs.Run(trial, run.cap, True)
        return OfficialGeM(old, dino, superpoint)
    old = reace_gem.Run(trial, run.cap)
    if run.mode == "none" and old in reace_gem.RUNS:
        return reace_gem.ReaceGeM(old, dino, superpoint)
    return None


def check_parity(
    dino: nn.Module,
    superpoint: nn.Module,
    images: torch.Tensor,
    runs: Tuple[Run, ...] = RUNS,
    atol: float = 1e-5,
) -> List[str]:
    """Compare every baseline with its reference on the same backbone.

    Returns:
        Names of the compared runs.

    Raises:
        CheckError: If backbones differ or descriptors disagree.
    """
    checked = []
    for run in runs:
        reference = reference_model(run, dino, superpoint)
        if reference is None:
            continue
        model = ClsGeM(run, dino, superpoint).to(images.device)
        reference = reference.to(images.device)
        require(model.dino is reference.dino is dino, f"{run.name}: backbones differ")
        same = model.superpoint is reference.superpoint
        require(same, f"{run.name}: detectors differ")
        ours, theirs = model(images).float(), reference(images).float()
        require(ours.shape == theirs.shape, f"{run.name}: shape mismatch")
        gap = (ours - theirs).abs().max().item()
        require(gap <= atol, f"{run.name}: differs from reference by {gap:.2e}")
        checked.append(run.name)
    return checked
