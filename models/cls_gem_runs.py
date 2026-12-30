"""Experiment matrix and datasets of the P1 CLS contribution study."""
from typing import NamedTuple, Optional, Tuple

WIDTH = 768
CAPS = (64, 128, 256, 1536)
IMAGE_SIZE = (322, 322)
# How CLS enters the descriptor: not at all, alone, before GeM, or after GeM.
MODES = ("none", "only", "before", "after")
DATASETS = (
    "MSLS",
    "MSLS_Challenge_Test",
    "MSLS_blur",
    "MSLS_weather",
    "baidu",
    "Nordland",
    "SVOX",
    "SVOX_robotcar_sun",
    "SVOX_robotcar_snow",
    "SVOX_robotcar_rain",
    "SVOX_robotcar_night",
    "SVOX_robotcar_overcast",
)
# Configurations already evaluated by eval_reace_gem.py on the same backbone.
REUSABLE = ("T1", "T2_k256", "T2_k1536")


class Run(NamedTuple):
    """One evaluated configuration.

    Attributes:
        trial: Label written to the CSV, such as ``T2_cls`` or ``P1.2``.
        mode: One of ``MODES``.
        cap: Keypoint cap, or None when SuperPoint is unused.
    """

    trial: str
    mode: str
    cap: Optional[int] = None

    @property
    def name(self) -> str:
        """Return a file-safe label such as ``T2_k64_cls`` or ``P1_2_k64``."""
        base = self.trial.replace(".", "_")
        if self.cap is None:
            return base
        if self.mode == "after":
            return f"T2_k{self.cap}_cls"
        return f"{base}_k{self.cap}"

    @property
    def dim(self) -> int:
        """Return the descriptor dimension."""
        return 2 * WIDTH if self.mode == "after" else WIDTH

    @property
    def sampled(self) -> bool:
        """Return True when SuperPoint keypoints select the tokens."""
        return self.cap is not None


def _capped(trial: str, mode: str) -> Tuple[Run, ...]:
    """Return one sampled run per keypoint cap."""
    return tuple(Run(trial, mode, cap) for cap in CAPS)


RUNS = (
    Run("T1", "none"),
    *_capped("T2", "none"),
    Run("T1_cls", "after"),
    *_capped("T2_cls", "after"),
    Run("P1.1", "only"),
    *_capped("P1.2", "before"),
)
RUN_BY_NAME = {run.name: run for run in RUNS}


def launch_order() -> Tuple[str, ...]:
    """Return run names with reusable baselines last.

    Fresh sampled runs store keypoint counts that the reused rows then read.
    """
    fresh = tuple(run.name for run in RUNS if run.name not in REUSABLE)
    return fresh + REUSABLE
