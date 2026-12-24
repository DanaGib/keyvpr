"""MSLS_Test loader that keeps the official challenge image lists."""
from pathlib import Path

import numpy as np

from dataloaders.dataset_roots import msls_challenge_root, msls_test_index_dir
from dataloaders.folder_vpr import FolderVPRDataset
from dataloaders.image_list import join_paths
from dataloaders.paths import require_dir, require_file


class MSLSTest(FolderVPRDataset):
    """Official MSLS_Test subset with no public ground truth.

    Args:
        input_transform: Optional torchvision transform.
    """

    def __init__(self, input_transform=None):
        root = require_dir(msls_challenge_root(), "MSLS_PATH")
        index_dir = msls_test_index_dir()
        db_index = require_file(index_dir / "msls_test_dbImages.npy", "VPR_INDEX_PATH")
        q_index = require_file(index_dir / "msls_test_qImages.npy", "VPR_INDEX_PATH")
        db_rel = np.load(db_index, allow_pickle=True)
        q_rel = np.load(q_index, allow_pickle=True)
        super().__init__(
            root,
            root,
            input_transform=input_transform,
            ground_truth=None,
            db_paths=join_paths(root, db_rel),
            q_paths=join_paths(root, q_rel),
        )

    def save_predictions(self, preds, path: str) -> None:
        """Write MSLS challenge prediction lines.

        Args:
            preds: Top-k database indices for each query.
            path: Output text file.
        """
        with open(path, "w") as handle:
            for i, pred in enumerate(preds):
                query = Path(self.qImages[i]).stem
                database = " ".join(Path(self.dbImages[j]).stem for j in pred)
                handle.write(f"{query} {database}\n")
