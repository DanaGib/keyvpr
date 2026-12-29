"""Build frozen official SALAD trial models and the shared SuperPoint detector."""
from typing import Dict, Optional, Tuple

import torch.nn as nn

from models.frozen_official_gem import OfficialGeM
from models.frozen_official_runs import CAPS, RUNS, Run
from models.frozen_official_salad import OfficialSalad
from models.official_salad import load_official_backbone, load_official_head
from models.superpoint import SuperPointFrontend

SUPERPOINT = {
    "max_keypoints": max(CAPS),
    "nms_radius": 4,
    "score_threshold": 0.005,
    "border": 4,
}


def build_superpoint() -> SuperPointFrontend:
    """Load the frozen SuperPoint detector used by every sampled run."""
    return SuperPointFrontend(**SUPERPOINT)


def build_models(
    dino: nn.Module,
    superpoint: Optional[SuperPointFrontend],
    head: Optional[nn.Module],
    runs: Tuple[Run, ...] = RUNS,
) -> Dict[Run, nn.Module]:
    """Build one frozen module per requested run.

    Args:
        dino: Frozen official SALAD DINOv2.
        superpoint: Shared detector, required by sampled runs.
        head: Frozen official SALAD aggregator, required by Group 2.
        runs: Subset of ``RUNS`` to construct.

    Returns:
        Mapping from run to eval-mode module.
    """
    models = {}
    for run in runs:
        if run.family == "gem":
            models[run] = OfficialGeM(run, dino, superpoint)
        else:
            if head is None:
                raise ValueError("SALAD runs need the frozen official head")
            models[run] = OfficialSalad(run, dino, head, superpoint)
    return models


def load_trial_encoders(need_salad_head: bool):
    """Load the frozen official backbone and, if needed, the SALAD head."""
    dino = load_official_backbone()
    head = load_official_head() if need_salad_head else None
    return dino, build_superpoint(), head
