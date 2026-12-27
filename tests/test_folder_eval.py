"""Two-folder Berton evaluation loading."""
from pathlib import Path

import numpy as np
from PIL import Image

from evalkit.datasets import get_folder_dataset


def _write_utm_image(folder: Path, east: float, north: float) -> None:
    """Write one tiny JPEG whose name carries UTM coordinates."""
    name = f"@{east}@{north}@17@T@0@0@.jpg"
    Image.new("RGB", (4, 4), color=(8, 8, 8)).save(folder / name)


def test_folder_eval_builds_utm_positives(tmp_path):
    """A labelled folder pair uses the default 25 m UTM radius."""
    db_dir = tmp_path / "database"
    q_dir = tmp_path / "queries"
    db_dir.mkdir()
    q_dir.mkdir()
    _write_utm_image(db_dir, 0.0, 0.0)
    _write_utm_image(db_dir, 100.0, 0.0)
    _write_utm_image(q_dir, 10.0, 0.0)
    dataset, n_ref, n_q, ground_truth = get_folder_dataset(str(db_dir), str(q_dir))
    assert n_ref == 2
    assert n_q == 1
    assert list(ground_truth[0]) == [0]
    assert Path(dataset.dbImages[0]).name.startswith("@0")


def test_folder_eval_can_skip_labels(tmp_path):
    """``use_labels=False`` leaves ground truth unset."""
    db_dir = tmp_path / "database"
    q_dir = tmp_path / "queries"
    db_dir.mkdir()
    q_dir.mkdir()
    _write_utm_image(db_dir, 0.0, 0.0)
    _write_utm_image(q_dir, 0.0, 0.0)
    _, _, _, ground_truth = get_folder_dataset(
        str(db_dir), str(q_dir), use_labels=False
    )
    assert ground_truth is None
    assert isinstance(np.array([1]), np.ndarray)
