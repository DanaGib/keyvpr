"""Official Baidu Mall (IDL_dataset_cvpr17) loader for VPR evaluation."""
import os
from pathlib import Path

import numpy as np
from PIL import Image
from torch.utils.data import Dataset

from dataloaders.dataset_roots_extra import baidu_original_root
from dataloaders.paths import require_dir
from utils.baidu_original_gt import assert_stems_match, build_gt_xyz, parse_cop

_DEFAULT_THRESHOLD_M = float(os.environ.get("BAIDU_ORIGINAL_THRESHOLD_M", 10.0))


class BaiduOriginalDataset(Dataset):
    """Official Baidu Mall (IDL_dataset_cvpr17) test set for VPR evaluation.

    Ground truth mirrors AnyLoc's default protocol: 3D Euclidean
    NearestNeighbors radius search on (x, y, z) camera positions
    parsed from .camera pose files, with no angular filtering.

    Args:
        input_transform: Optional torchvision transform pipeline.
        threshold_m: Positive-match radius in metres.  Defaults to
            BAIDU_ORIGINAL_THRESHOLD_M env var, then 10.0 (AnyLoc/SegVLAD
            standard for this split).  Use 25.0 to match VPR-methods-evaluation.
    """

    def __init__(self, input_transform=None, threshold_m: float = None):
        root = require_dir(baidu_original_root(), "BAIDU_ORIGINAL_PATH")
        db_img_dir = require_dir(root / "training_images_undistort", "BAIDU_ORIGINAL_PATH")
        db_gt_dir = require_dir(root / "training_gt", "BAIDU_ORIGINAL_PATH")
        q_img_dir = require_dir(root / "query_images_undistort", "BAIDU_ORIGINAL_PATH")
        q_gt_dir = require_dir(root / "query_gt", "BAIDU_ORIGINAL_PATH")

        self.input_transform = input_transform
        threshold = threshold_m if threshold_m is not None else _DEFAULT_THRESHOLD_M

        db_files = sorted(os.listdir(db_img_dir))
        db_gt_files = sorted(os.listdir(db_gt_dir))
        q_files = sorted(os.listdir(q_img_dir))
        q_gt_files = sorted(os.listdir(q_gt_dir))

        assert_stems_match(db_files, db_gt_files)
        assert_stems_match(q_files, q_gt_files)

        self.dbImages = [str(db_img_dir / f) for f in db_files]
        self.qImages = [str(q_img_dir / f) for f in q_files]
        self.images = self.dbImages + self.qImages
        self.num_references = len(self.dbImages)
        self.num_queries = len(self.qImages)

        print(
            f"[BaiduOriginalDataset] split=IDL_cvpr17  "
            f"db={self.num_references}  q={self.num_queries}  "
            f"threshold={threshold}m  coord=XYZ-from-.camera"
        )

        db_xyz = np.array([parse_cop(db_gt_dir / f) for f in db_gt_files])
        q_xyz = np.array([parse_cop(q_gt_dir / f) for f in q_gt_files])
        self.ground_truth = build_gt_xyz(q_xyz, db_xyz, threshold)

    def __getitem__(self, index: int):
        img = Image.open(self.images[index]).convert("RGB")
        if self.input_transform:
            img = self.input_transform(img)
        return img, index

    def __len__(self) -> int:
        return len(self.images)
