"""Constructors for folder-style VPR datasets."""
from pathlib import Path

from dataloaders.dataset_roots import (
    msls_val_root,
    nordland_root,
    pitts250k_split,
    pitts30k_split,
    sped_gt_path,
    sped_root,
)
from dataloaders.folder_vpr import FolderVPRDataset
from dataloaders.gt_rules import (
    haversine_ground_truth,
    load_npy_ground_truth,
    sequential_ground_truth,
    utm_ground_truth,
)
from dataloaders.paths import require_dir, require_file

GPS_M = 25.0
SVOX_M = 10.0


def _folder(db_dir: Path, q_dir: Path, transform, ground_truth=None, **kwargs):
    """Build a FolderVPRDataset and attach ground truth."""
    dataset = FolderVPRDataset(db_dir, q_dir, transform, ground_truth, **kwargs)
    return dataset


def build_pitts30k(split: str, transform):
    """Load pitts30k val or test with 25 m haversine positives."""
    db_dir, q_dir = pitts30k_split(split)
    dataset = _folder(db_dir, q_dir, transform)
    dataset.set_ground_truth(
        haversine_ground_truth(dataset.dbImages, dataset.qImages, GPS_M)
    )
    return dataset


def build_pitts250k(transform):
    """Load pitts250k test with 25 m UTM positives."""
    db_dir, q_dir = pitts250k_split()
    dataset = _folder(db_dir, q_dir, transform)
    dataset.set_ground_truth(
        utm_ground_truth(dataset.dbImages, dataset.qImages, GPS_M)
    )
    return dataset


def build_msls(transform, query_dir: str = "query"):
    """Load MSLS val, optionally with a degraded query folder."""
    root = require_dir(msls_val_root(), "MSLS_VAL_PATH")
    dataset = _folder(root / "database", root / query_dir, transform)
    dataset.set_ground_truth(
        haversine_ground_truth(dataset.dbImages, dataset.qImages, GPS_M)
    )
    return dataset


def build_nordland(transform):
    """Load Nordland with sequential +/- 2 frame positives."""
    root = require_dir(nordland_root(), "NORDLAND_PATH")
    db_list = require_file(root / "database_images_paths.txt", "NORDLAND_PATH")
    q_list = require_file(root / "queries_images_paths.txt", "NORDLAND_PATH")
    dataset = _folder(
        root / "database", root / "queries", transform, db_list=db_list, q_list=q_list
    )
    dataset.set_ground_truth(
        sequential_ground_truth(dataset.num_queries, dataset.num_references)
    )
    return dataset


def build_sped(transform):
    """Load SPED from ref/query folders and the leftover GT index."""
    root = require_dir(sped_root(), "SPED_PATH")
    dataset = _folder(root / "ref", root / "query", transform)
    dataset.set_ground_truth(load_npy_ground_truth(sped_gt_path()))
    return dataset
