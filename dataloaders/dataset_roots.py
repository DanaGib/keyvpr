"""Path resolvers for Pittsburgh, MSLS, Nordland, and SPED."""
from pathlib import Path
from typing import Tuple

from dataloaders.paths import datasets_root, env_path, first_existing, index_root
from dataloaders.split_paths import berton_root, resolve_split


def pitts30k_split(split: str) -> Tuple[Path, Path]:
    """Return database and query folders for a pitts30k split."""
    local = Path("/home/eng/giborda/delavpr/datasets/pitts30k") / split
    return resolve_split(
        "PITTS_PATH", berton_root("pitts30k", split), [local], env_split=split
    )


def pitts250k_split() -> Tuple[Path, Path]:
    """Return pitts250k test database and query folders."""
    return resolve_split("PITTS250K_PATH", berton_root("pitts250k", "test"), [])


def msls_val_split(query_dir: str = "query") -> Tuple[Path, Path]:
    """Return MSLS val database and query folders."""
    compat = datasets_root() / "msls" / "val"
    if query_dir == "query":
        try:
            return resolve_split(
                "MSLS_VAL_PATH", berton_root("msls", "val"), [], q_name="queries"
            )
        except FileNotFoundError:
            return resolve_split(
                "MSLS_VAL_PATH", compat, [compat], q_name="query"
            )
    return resolve_split(
        "MSLS_VAL_PATH", berton_root("msls", "val"), [compat], q_name=query_dir
    )


def msls_challenge_root() -> Path:
    """Return the MSLS challenge image root."""
    return env_path("MSLS_PATH", datasets_root() / "msls_challenge")


def msls_challenge_gt_root() -> Path:
    """Return the MSLS challenge ground-truth metadata root."""
    default = first_existing(
        datasets_root() / "msls_challenge_gt" / "test",
        Path("/home/eng/giborda/delavpr/datasets/msls_challenge_GT/test_meta"),
    ) or datasets_root() / "msls_challenge_gt" / "test"
    return env_path("MSLS_CHALLENGE_GT_PATH", default)


def msls_test_index_dir() -> Path:
    """Return the official MSLS_Test image-list directory."""
    return index_root() / "msls_test"


def nordland_split() -> Tuple[Path, Path]:
    """Return Nordland test database and query folders."""
    return resolve_split(
        "NORDLAND_PATH",
        berton_root("nordland", "test"),
        [datasets_root() / "nordland" / "test"],
    )


def sped_split() -> Tuple[Path, Path]:
    """Return the current 607/607 SPED ref and query folders."""
    return resolve_split(
        "SPED_PATH",
        datasets_root() / "SPEDTEST",
        [],
        db_name="ref",
        q_name="query",
    )


def sped_gt_path() -> Path:
    """Return the SPED ground-truth index file."""
    return index_root() / "SPED" / "SPED_gt.npy"
