"""Registry coverage and shared folder-loader behaviour."""
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from evalkit.builders import REGISTRY, build_dataset
from evalkit.dataset_list import KNOWN_DATASETS
from dataloaders.folder_vpr import FolderVPRDataset
from dataloaders.gt_rules import sequential_ground_truth


def test_registry_covers_known_datasets():
    """Every public dataset name has a registry constructor."""
    missing = [name for name in KNOWN_DATASETS if name.lower() not in REGISTRY]
    assert missing == []


def test_unknown_dataset_raises():
    """Unknown names fail before any folder is opened."""
    with pytest.raises(ValueError, match="Unknown dataset"):
        build_dataset("not_a_dataset", None, None, None)


def test_folder_loader_lists_database_then_queries(tmp_path):
    """FolderVPRDataset concatenates database images before queries."""
    db_dir = tmp_path / "database"
    q_dir = tmp_path / "queries"
    db_dir.mkdir()
    q_dir.mkdir()
    Image.new("RGB", (4, 4), color=(1, 2, 3)).save(db_dir / "a.jpg")
    Image.new("RGB", (4, 4), color=(4, 5, 6)).save(q_dir / "b.jpg")
    dataset = FolderVPRDataset(db_dir, q_dir)
    dataset.set_ground_truth(sequential_ground_truth(1, 1, window=0))
    assert dataset.num_references == 1
    assert dataset.num_queries == 1
    assert Path(dataset.images[0]).name == "a.jpg"
    assert Path(dataset.images[1]).name == "b.jpg"
    image, index = dataset[0]
    assert index == 0
    assert image.size == (4, 4)
    assert np.array_equal(dataset.ground_truth[0], np.array([0]))
