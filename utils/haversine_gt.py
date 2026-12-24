"""Haversine ground-truth helpers for GPS-encoded VPR filenames."""
from pathlib import Path
from typing import Sequence, Tuple

import numpy as np


def parse_lat_lon(filename: str) -> Tuple[float, float]:
    """Return ``(lat, lon)`` from a Berton ``@`` filename.

    Args:
        filename: Full path or bare filename.

    Returns:
        Latitude and longitude in degrees.
    """
    parts = Path(filename).name.split("@")
    return float(parts[5]), float(parts[6])


def haversine_matrix(
    lat_q: np.ndarray, lon_q: np.ndarray, lat_db: np.ndarray, lon_db: np.ndarray,
) -> np.ndarray:
    """Return query-to-database haversine distances in metres."""
    radius = 6_371_000.0
    phi_q = np.radians(lat_q)[:, None]
    phi_db = np.radians(lat_db)[None, :]
    dphi = phi_db - phi_q
    dlam = np.radians(lon_db)[None, :] - np.radians(lon_q)[:, None]
    hav = (
        np.sin(dphi / 2) ** 2
        + np.cos(phi_q) * np.cos(phi_db) * np.sin(dlam / 2) ** 2
    )
    return 2.0 * radius * np.arcsin(np.sqrt(np.clip(hav, 0.0, 1.0)))


def build_gt_haversine_files(
    q_files: Sequence[str], db_files: Sequence[str], threshold_m: float,
) -> np.ndarray:
    """Build positives from lat/lon fields in query and database filenames."""
    lat_db = np.array([parse_lat_lon(name)[0] for name in db_files])
    lon_db = np.array([parse_lat_lon(name)[1] for name in db_files])
    lat_q = np.array([parse_lat_lon(name)[0] for name in q_files])
    lon_q = np.array([parse_lat_lon(name)[1] for name in q_files])
    dist = haversine_matrix(lat_q, lon_q, lat_db, lon_db)
    ground_truth = np.empty(len(q_files), dtype=object)
    for i in range(len(q_files)):
        ground_truth[i] = np.where(dist[i] < threshold_m)[0]
    return ground_truth
