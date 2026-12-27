"""Shared database-then-queries dataset used by folder-style VPR splits."""
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
from PIL import Image, ImageFile
from torch.utils.data import Dataset

from dataloaders.image_list import resolve_image_paths
from dataloaders.paths import require_dir

ImageFile.LOAD_TRUNCATED_IMAGES = True


class FolderVPRDataset(Dataset):
    """Load a VPR split as database images followed by query images.

    Args:
        db_dir: Database image folder.
        q_dir: Query image folder.
        input_transform: Optional torchvision transform.
        ground_truth: Optional per-query positive index arrays.
        db_names: Optional explicit database filenames.
        q_names: Optional explicit query filenames.
        db_list: Optional database path-list file.
        q_list: Optional query path-list file.
        db_paths: Optional absolute database paths.
        q_paths: Optional absolute query paths.
        positive_dist_threshold: Optional UTM radius used when labels are on.
        use_labels: When False, leave ``ground_truth`` unset.
    """

    def __init__(
        self,
        db_dir: Path,
        q_dir: Path,
        input_transform=None,
        ground_truth: Optional[np.ndarray] = None,
        db_names: Optional[Sequence[str]] = None,
        q_names: Optional[Sequence[str]] = None,
        db_list: Optional[Path] = None,
        q_list: Optional[Path] = None,
        db_paths: Optional[Sequence[str]] = None,
        q_paths: Optional[Sequence[str]] = None,
        positive_dist_threshold: Optional[float] = None,
        use_labels: bool = True,
    ):
        self.input_transform = input_transform
        if db_paths is None:
            require_dir(db_dir, "the dataset path")
            self.dbImages = resolve_image_paths(Path(db_dir), db_names, db_list)
        else:
            self.dbImages = list(db_paths)
        if q_paths is None:
            require_dir(q_dir, "the dataset path")
            self.qImages = resolve_image_paths(Path(q_dir), q_names, q_list)
        else:
            self.qImages = list(q_paths)
        self.images = self.dbImages + self.qImages
        self.num_references = len(self.dbImages)
        self.num_queries = len(self.qImages)
        self.ground_truth = ground_truth
        if ground_truth is None and use_labels and positive_dist_threshold is not None:
            from dataloaders.gt_rules import utm_ground_truth

            self.ground_truth = utm_ground_truth(
                self.dbImages, self.qImages, positive_dist_threshold
            )

    def __getitem__(self, index: int):
        """Return one transformed RGB image and its index."""
        image = Image.open(self.images[index]).convert("RGB")
        if self.input_transform:
            image = self.input_transform(image)
        return image, index

    def __len__(self) -> int:
        """Return the number of database plus query images."""
        return len(self.images)

    def set_ground_truth(self, ground_truth: Optional[np.ndarray]) -> None:
        """Attach positives after the image lists are known."""
        self.ground_truth = ground_truth
