"""Constructors for folder-style VPR datasets."""
from pathlib import Path

from dataloaders.dataset_roots import (
    msls_val_split,
    nordland_split,
    pitts250k_split,
    pitts30k_split,
    sped_gt_path,
    sped_split,
)
from dataloaders.folder_vpr import FolderVPRDataset
from dataloaders.gt_rules import (
    haversine_ground_truth,
    load_npy_ground_truth,
    sequential_ground_truth,
    utm_ground_truth,
)

GPS_M = 25.0
SVOX_M = 10.0


def _folder(db_dir: Path, q_dir: Path, transform, **kwargs):
    """Build a FolderVPRDataset from two image folders."""
    return FolderVPRDataset(db_dir, q_dir, transform, **kwargs)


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
    db_dir, q_dir = msls_val_split(query_dir)
    dataset = _folder(db_dir, q_dir, transform)
    dataset.set_ground_truth(
        haversine_ground_truth(dataset.dbImages, dataset.qImages, GPS_M)
    )
    return dataset


def build_nordland(transform):
    """Load Nordland with sequential +/- 2 frame positives."""
    db_dir, q_dir = nordland_split()
    dataset = _folder(db_dir, q_dir, transform)
    dataset.set_ground_truth(
        sequential_ground_truth(dataset.num_queries, dataset.num_references)
    )
    return dataset


def build_sped(transform):
    """Load SPED from ref/query folders and the leftover GT index."""
    db_dir, q_dir = sped_split()
    dataset = _folder(db_dir, q_dir, transform)
    dataset.set_ground_truth(load_npy_ground_truth(sped_gt_path()))
    return dataset
