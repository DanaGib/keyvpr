"""Named runs for the frozen official SALAD trials."""
from typing import NamedTuple, Optional, Tuple

CAPS = (256, 1536)
GEM_TRIALS = ("T1", "T2", "T3")
SALAD_TRIALS = ("salad_T1", "salad_T2")


class Run(NamedTuple):
    """One evaluated setup.

    Attributes:
        trial: Trial label, including the ``salad_`` prefix for Group 2.
        cap: SuperPoint cap, or None for dense runs.
        use_cls: If True, concatenate CLS after GeM.
    """

    trial: str
    cap: Optional[int] = None
    use_cls: bool = False

    @property
    def name(self) -> str:
        """Return a cache label such as ``T2_k256_cls`` or ``salad_T1``."""
        parts = [self.trial]
        if self.cap is not None:
            parts.append(f"k{self.cap}")
        if self.use_cls:
            parts.append("cls")
        return "_".join(parts)

    @property
    def family(self) -> str:
        """Return ``gem`` or ``salad``."""
        return "salad" if self.trial.startswith("salad_") else "gem"


def gem_runs() -> Tuple[Run, ...]:
    """Return Group 1 GeM runs and Group 3 CLS-on copies."""
    base = (
        Run("T1"),
        *(Run("T2", cap) for cap in CAPS),
        *(Run("T3", cap) for cap in CAPS),
    )
    cls_on = tuple(Run(run.trial, run.cap, True) for run in base)
    return base + cls_on


def salad_runs() -> Tuple[Run, ...]:
    """Return Group 2 SALAD-head runs."""
    return (Run("salad_T1"), *(Run("salad_T2", cap) for cap in CAPS))


RUNS = gem_runs() + salad_runs()
RUN_BY_NAME = {run.name: run for run in RUNS}
