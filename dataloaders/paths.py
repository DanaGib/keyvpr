"""Shared dataset-root helpers for KeyVPR loaders."""
import os
from pathlib import Path
from typing import Optional, Union

PathLike = Union[str, Path]

REPO_ROOT = Path(__file__).resolve().parents[1]


def datasets_root() -> Path:
    """Return the shared image-dataset root.

    Returns:
        ``DATASETS_ROOT`` if set, otherwise ``/home/shared/datasets``.
    """
    return Path(os.environ.get("DATASETS_ROOT", "/home/shared/datasets"))


def index_root() -> Path:
    """Return the directory that holds leftover index and GT files.

    Returns:
        ``VPR_INDEX_PATH`` if set, otherwise ``<repo>/datasets``.
    """
    return Path(os.environ.get("VPR_INDEX_PATH", str(REPO_ROOT / "datasets")))


def env_path(var_name: str, default: PathLike) -> Path:
    """Return an environment override or the given default path.

    Args:
        var_name: Environment variable that may override the default.
        default: Path used when the variable is unset.

    Returns:
        Resolved path object. The path is not required to exist yet.
    """
    return Path(os.environ.get(var_name, str(default)))


def require_dir(path: PathLike, env_var: str) -> Path:
    """Return ``path`` if it is an existing directory.

    Args:
        path: Directory to check.
        env_var: Variable to mention when the directory is missing.

    Returns:
        The same path as a ``Path``.

    Raises:
        FileNotFoundError: If ``path`` is missing or not a directory.
    """
    resolved = Path(path)
    if not resolved.is_dir():
        raise FileNotFoundError(
            f"Dataset directory not found: {resolved}. Set {env_var}."
        )
    return resolved


def require_file(path: PathLike, env_var: str) -> Path:
    """Return ``path`` if it is an existing file.

    Args:
        path: File to check.
        env_var: Variable to mention when the file is missing.

    Returns:
        The same path as a ``Path``.

    Raises:
        FileNotFoundError: If ``path`` is missing or not a file.
    """
    resolved = Path(path)
    if not resolved.is_file():
        raise FileNotFoundError(
            f"Dataset file not found: {resolved}. Set {env_var}."
        )
    return resolved


def first_existing(*candidates: Optional[PathLike]) -> Optional[Path]:
    """Return the first candidate that exists on disk.

    Args:
        candidates: Paths to test in order. ``None`` values are skipped.

    Returns:
        The first existing path, or ``None`` if none exist.
    """
    for candidate in candidates:
        if candidate is None:
            continue
        path = Path(candidate)
        if path.exists():
            return path
    return None
