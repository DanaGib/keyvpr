"""Persist salad_T2 Sinkhorn fill rates beside descriptor caches."""
from pathlib import Path
from typing import Optional


def fill_path(cache_dir: Path) -> Path:
    """Return the sidecar path for one run and dataset."""
    return Path(cache_dir) / "fill_rate.txt"


def write_fill_rate(cache_dir: Path, rate: Optional[float]) -> None:
    """Save the fill rate when the run produced one."""
    if rate is None:
        return
    path = fill_path(cache_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"{rate:.6f}\n")


def read_fill_rate(cache_dir: Path) -> str:
    """Return a saved fill rate, or an empty string if none exists."""
    path = fill_path(cache_dir)
    if not path.exists():
        return ""
    return path.read_text().strip()
