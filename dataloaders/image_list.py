"""List VPR images from a folder or an optional path-list file."""
from pathlib import Path
from typing import Iterable, List, Optional, Sequence

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def list_image_names(folder: Path) -> List[str]:
    """Return sorted image filenames directly inside ``folder``.

    Args:
        folder: Directory that contains the images.

    Returns:
        Sorted filenames with a known image suffix.

    Raises:
        FileNotFoundError: If ``folder`` is missing or contains no images.
    """
    if not folder.is_dir():
        raise FileNotFoundError(f"Image folder not found: {folder}")
    names = sorted(
        path.name for path in folder.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )
    if not names:
        raise FileNotFoundError(f"No images found in {folder}")
    return names


def read_path_list(list_file: Path) -> List[str]:
    """Read one relative image path per line.

    Args:
        list_file: Text file written by the dataset formatter.

    Returns:
        Non-empty path strings in file order.
    """
    names = [line.strip() for line in list_file.read_text().splitlines()]
    return [name for name in names if name]


def resolve_image_paths(
    folder: Path,
    names: Optional[Sequence[str]] = None,
    list_file: Optional[Path] = None,
) -> List[str]:
    """Build absolute image paths for one database or query folder.

    Args:
        folder: Directory that contains the images.
        names: Optional explicit filenames or relative paths.
        list_file: Optional Berton-style ``*_images_paths.txt`` file.

    Returns:
        Absolute image paths as strings.
    """
    sidecar = Path(str(folder) + "_images_paths.txt")
    if names is None and list_file is None and sidecar.is_file():
        list_file = sidecar
    if names is None and list_file is not None and list_file.is_file():
        names = read_path_list(list_file)
    if names is None:
        names = list_image_names(folder)
    return [str(folder / name) for name in names]


def join_paths(root: Path, relative_paths: Iterable[str]) -> List[str]:
    """Join relative dataset paths onto an image root.

    Args:
        root: Dataset root directory.
        relative_paths: Paths stored in an official index file.

    Returns:
        Absolute image paths as strings.
    """
    return [str(root / rel) for rel in relative_paths]
