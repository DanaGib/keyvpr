"""Ground-truth builders shared by folder-style VPR datasets."""
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
from sklearn.neighbors import NearestNeighbors

from utils.haversine_gt import build_gt_haversine_files
from utils.utm_gt import build_gt_utm, parse_utm


def utm_ground_truth(
    db_paths: Sequence[str], q_paths: Sequence[str], threshold_m: float,
) -> np.ndarray:
    """Build UTM radius positives from Berton-style filenames."""
    e_db = np.array([parse_utm(path)[0] for path in db_paths])
    n_db = np.array([parse_utm(path)[1] for path in db_paths])
    e_q = np.array([parse_utm(path)[0] for path in q_paths])
    n_q = np.array([parse_utm(path)[1] for path in q_paths])
    return build_gt_utm(e_q, n_q, e_db, n_db, threshold_m)


def haversine_ground_truth(
    db_paths: Sequence[str], q_paths: Sequence[str], threshold_m: float,
) -> np.ndarray:
    """Build lat/lon radius positives from Berton-style filenames."""
    return build_gt_haversine_files(q_paths, db_paths, threshold_m)


def sequential_ground_truth(num_queries: int, num_references: int, window: int = 2):
    """Match query i to database frames within ``+/- window``."""
    return np.array(
        [
            np.arange(max(0, i - window), min(num_references, i + window + 1))
            for i in range(num_queries)
        ],
        dtype=object,
    )


def identity_ground_truth(num_queries: int) -> np.ndarray:
    """Match query i to database index i."""
    return np.array([np.array([i]) for i in range(num_queries)], dtype=object)


def xy_ground_truth(
    db_paths: Sequence[str], q_paths: Sequence[str], threshold_m: float,
) -> np.ndarray:
    """Build XY radius positives from ``@x@y@`` filenames."""
    def parse_xy(path: str) -> tuple:
        parts = Path(path).name.split("@")
        return float(parts[1]), float(parts[2])

    db_xy = np.array([parse_xy(path) for path in db_paths])
    q_xy = np.array([parse_xy(path) for path in q_paths])
    knn = NearestNeighbors(n_jobs=-1)
    knn.fit(db_xy)
    indices = knn.radius_neighbors(q_xy, radius=threshold_m, return_distance=False)
    ground_truth = np.empty(len(q_paths), dtype=object)
    for i, idx in enumerate(indices):
        ground_truth[i] = idx
    return ground_truth


def load_npy_ground_truth(path: Path) -> np.ndarray:
    """Load a pickled per-query ground-truth array."""
    if not path.is_file():
        raise FileNotFoundError(
            f"Ground-truth file not found: {path}. Set VPR_INDEX_PATH."
        )
    return np.load(path, allow_pickle=True)
