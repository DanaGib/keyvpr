"""Path resolvers for Pittsburgh, MSLS, Nordland, and SPED."""
from pathlib import Path
from typing import Tuple

from dataloaders.paths import (
    datasets_root,
    env_path,
    first_existing,
    index_root,
    require_dir,
)


def pitts30k_root() -> Path:
    """Return the Pittsburgh 30k image root with val/test folders."""
    shared = datasets_root() / "pitts30k"
    local = Path("/home/eng/giborda/delavpr/datasets/pitts30k")
    formatted = shared if (shared / "test" / "database").is_dir() else None
    default = first_existing(formatted, local) or local
    return env_path("PITTS_PATH", default)


def pitts30k_split(split: str) -> Tuple[Path, Path]:
    """Return database and query folders for a pitts30k split."""
    root = require_dir(pitts30k_root() / split, "PITTS_PATH")
    return root / "database", root / "queries"


def pitts250k_split() -> Tuple[Path, Path]:
    """Return pitts250k test database and query folders."""
    root = env_path(
        "PITTS250K_PATH", datasets_root() / "pitts250k" / "images" / "test"
    )
    root = require_dir(root, "PITTS250K_PATH")
    return root / "database", root / "queries"


def msls_val_root() -> Path:
    """Return the MSLS validation image root."""
    return env_path("MSLS_VAL_PATH", datasets_root() / "msls" / "val")


def msls_challenge_root() -> Path:
    """Return the MSLS challenge image root."""
    return env_path("MSLS_PATH", datasets_root() / "msls_challenge")


def msls_challenge_gt_root() -> Path:
    """Return the MSLS challenge ground-truth metadata root."""
    default = Path("/home/eng/giborda/delavpr/datasets/msls_challenge_GT/test_meta")
    return env_path("MSLS_CHALLENGE_GT_PATH", default)


def msls_test_index_dir() -> Path:
    """Return the official MSLS_Test image-list directory."""
    return index_root() / "msls_test"


def nordland_root() -> Path:
    """Return the Nordland test image root."""
    return env_path("NORDLAND_PATH", datasets_root() / "nordland" / "test")


def sped_root() -> Path:
    """Return the SPED image root with ``ref`` and ``query`` folders."""
    return env_path("SPED_PATH", datasets_root() / "SPEDTEST")


def sped_gt_path() -> Path:
    """Return the SPED ground-truth index file."""
    return index_root() / "SPED" / "SPED_gt.npy"
