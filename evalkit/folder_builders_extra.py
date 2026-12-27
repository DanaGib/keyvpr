"""Constructors for AmsterTime, SVOX, RobotCar, and Berton Baidu."""
import os

from dataloaders.dataset_roots_extra import amstertime_split, baidu_split, svox_split
from dataloaders.folder_vpr import FolderVPRDataset
from dataloaders.gt_rules import identity_ground_truth, utm_ground_truth, xy_ground_truth
from evalkit.folder_builders import SVOX_M


def build_amstertime(transform):
    """Load AmsterTime with 1-to-1 filename positives."""
    db_dir, q_dir = amstertime_split()
    dataset = FolderVPRDataset(db_dir, q_dir, transform)
    db_names = [path.split("/")[-1] for path in dataset.dbImages]
    q_names = [path.split("/")[-1] for path in dataset.qImages]
    if db_names != q_names:
        raise ValueError("AmsterTime database and query filenames do not match.")
    dataset.set_ground_truth(identity_ground_truth(dataset.num_queries))
    return dataset


def build_svox(transform, query_folder: str = "queries"):
    """Load SVOX gallery queries with 10 m UTM positives."""
    db_dir, q_dir = svox_split(query_folder)
    dataset = FolderVPRDataset(db_dir, q_dir, transform)
    dataset.set_ground_truth(
        utm_ground_truth(dataset.dbImages, dataset.qImages, SVOX_M)
    )
    return dataset


def build_baidu(transform, threshold_m=None):
    """Load the Berton Baidu split with XY radius positives."""
    db_dir, q_dir = baidu_split()
    threshold = threshold_m
    if threshold is None:
        threshold = float(os.environ.get("BAIDU_THRESHOLD_M", 25.0))
    dataset = FolderVPRDataset(db_dir, q_dir, transform)
    dataset.set_ground_truth(
        xy_ground_truth(dataset.dbImages, dataset.qImages, threshold)
    )
    return dataset
