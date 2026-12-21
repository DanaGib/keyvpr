"""Shared constants for the pretrained VPR comparison trial."""
from typing import Dict, List

TRIAL_MODELS: List[str] = [
    "mixvpr_512",
    "mixvpr_4096",
    "salad",
    "cricavpr",
    "selavpr",
]
BACKBONES: Dict[str, str] = {
    "mixvpr_512": "resnet50",
    "mixvpr_4096": "resnet50",
    "salad": "dinov2_vitb14",
    "cricavpr": "dinov2_vitb14",
    "selavpr": "dinov2_vitb14",
}
N_SMALL = 10_000
N_LARGE = 1_000_000
BYTES_PER_F32 = 4
K_RETRIEVE = 50
