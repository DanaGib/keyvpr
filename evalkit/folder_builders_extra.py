"""Constructors for AmsterTime, SVOX, RobotCar, and Berton Baidu."""
import os

from dataloaders.dataset_roots_extra import amstertime_root, baidu_root, svox_root
from dataloaders.folder_vpr import FolderVPRDataset
from dataloaders.gt_rules import identity_ground_truth, utm_ground_truth, xy_ground_truth
from dataloaders.paths import require_dir
from evalkit.folder_builders import SVOX_M


def build_amstertime(transform):
    """Load AmsterTime with 1-to-1 filename positives."""
    root = require_dir(amstertime_root() / "test", "AMSTERTIME_PATH")
    dataset = FolderVPRDataset(root / "database", root / "queries", transform)
    db_names = [path.split("/")[-1] for path in dataset.dbImages]
    q_names = [path.split("/")[-1] for path in dataset.qImages]
    if db_names != q_names:
        raise ValueError("AmsterTime database and query filenames do not match.")
    dataset.set_ground_truth(identity_ground_truth(dataset.num_queries))
    return dataset


def build_svox(transform, query_folder: str = "queries"):
    """Load SVOX gallery queries with 10 m UTM positives."""
    root = require_dir(svox_root(), "SVOX_PATH")
    dataset = FolderVPRDataset(
        root / "test" / "gallery", root / "test" / query_folder, transform
    )
    dataset.set_ground_truth(
        utm_ground_truth(dataset.dbImages, dataset.qImages, SVOX_M)
    )
    return dataset


def build_baidu(transform, threshold_m=None):
    """Load the Berton Baidu split with XY radius positives."""
    root = require_dir(baidu_root(), "BAIDU_PATH")
    threshold = threshold_m
    if threshold is None:
        threshold = float(os.environ.get("BAIDU_THRESHOLD_M", 25.0))
    dataset = FolderVPRDataset(root / "database", root / "queries", transform)
    dataset.set_ground_truth(
        xy_ground_truth(dataset.dbImages, dataset.qImages, threshold)
    )
    return dataset
