"""Resolve Berton split folders, then compatibility layouts."""
import os
from pathlib import Path
from typing import Optional, Sequence, Tuple

from dataloaders.paths import datasets_root, env_path

Split = Tuple[Path, Path]


def berton_root(name: str, split: str) -> Path:
    """Return ``$DATASETS_ROOT/<name>/images/<split>``."""
    return datasets_root() / name / "images" / split


def split_dirs(
    root: Path, db_name: str = "database", q_name: str = "queries",
) -> Optional[Split]:
    """Return database and query folders when both exist under ``root``."""
    db_dir, q_dir = root / db_name, root / q_name
    if db_dir.is_dir() and q_dir.is_dir():
        return db_dir, q_dir
    return None


def resolve_split(
    env_var: str,
    canonical: Path,
    compat: Sequence[Path],
    db_name: str = "database",
    q_name: str = "queries",
    env_split: Optional[str] = None,
) -> Split:
    """Return the first existing database/query pair.

    Args:
        env_var: Override that may point at a split root or dataset root.
        canonical: Berton ``images/<split>`` directory.
        compat: Fallback split roots used only when the canonical tree is missing.
        db_name: Database folder name.
        q_name: Query folder name.
        env_split: Optional split name appended to the override path.

    Returns:
        ``(database_dir, queries_dir)``.

    Raises:
        FileNotFoundError: If no candidate pair exists.
    """
    candidates = []
    if env_var in os.environ:
        override = env_path(env_var, canonical)
        if env_split:
            candidates.append(override / env_split)
        candidates.append(override)
    candidates.append(canonical)
    candidates.extend(compat)
    for root in candidates:
        found = split_dirs(root, db_name, q_name)
        if found is not None:
            return found
    raise FileNotFoundError(
        f"Dataset split not found: {canonical}. Set {env_var} or DATASETS_ROOT."
    )
