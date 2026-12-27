"""Unit tests for the dataset smoke-check helpers."""
import numpy as np
import pytest
from PIL import Image

from check_load import check_ground_truth, open_sample_images
from dataloaders.folder_vpr import FolderVPRDataset
from dataloaders.gt_rules import sequential_ground_truth


class _TinyDataset:
    """Minimal dataset stand-in for sample-image checks."""

    def __init__(self, num_references: int, num_queries: int):
        self.num_references = num_references
        self.num_queries = num_queries
        self.opened = []

    def __getitem__(self, index: int):
        self.opened.append(index)
        return index, index


def test_labelled_gt_must_match_query_count():
    """A labelled split fails when GT rows and queries differ."""
    check_ground_truth("SPED", 2, np.array([[0], [1]], dtype=object))
    with pytest.raises(ValueError, match="GT length"):
        check_ground_truth("SPED", 2, np.array([[0]], dtype=object))


def test_msls_test_must_stay_unlabelled():
    """MSLS_Test is the only named split allowed to omit GT."""
    check_ground_truth("MSLS_Test", 3, None)
    with pytest.raises(ValueError, match="missing ground truth"):
        check_ground_truth("MSLS", 3, None)
    with pytest.raises(ValueError, match="no public ground truth"):
        check_ground_truth("MSLS_Test", 3, np.array([[0]], dtype=object))


def test_open_sample_images_reads_first_db_and_query():
    """The smoke check opens index 0 and the first query index."""
    dataset = _TinyDataset(4, 2)
    open_sample_images(dataset)
    assert dataset.opened == [0, 4]


def test_open_sample_images_rejects_empty_split():
    """A split with no queries cannot be sampled."""
    with pytest.raises(IndexError, match="database and query"):
        open_sample_images(_TinyDataset(2, 0))


def test_open_sample_images_loads_real_folder_pair(tmp_path):
    """Opening samples works on a real FolderVPRDataset pair."""
    db_dir = tmp_path / "database"
    q_dir = tmp_path / "queries"
    db_dir.mkdir()
    q_dir.mkdir()
    Image.new("RGB", (4, 4), color=(1, 2, 3)).save(db_dir / "a.jpg")
    Image.new("RGB", (4, 4), color=(4, 5, 6)).save(q_dir / "b.jpg")
    dataset = FolderVPRDataset(db_dir, q_dir)
    dataset.set_ground_truth(sequential_ground_truth(1, 1, window=0))
    open_sample_images(dataset)
    check_ground_truth("toy", dataset.num_queries, dataset.ground_truth)
