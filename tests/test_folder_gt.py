"""Ground-truth helpers used by the shared folder loader."""
import numpy as np

from dataloaders.gt_rules import (
    haversine_ground_truth,
    identity_ground_truth,
    sequential_ground_truth,
    utm_ground_truth,
)


def test_sequential_window_clamps_to_database():
    """Nordland positives stay inside the database range."""
    ground_truth = sequential_ground_truth(num_queries=3, num_references=3, window=2)
    assert list(ground_truth[0]) == [0, 1, 2]
    assert list(ground_truth[2]) == [0, 1, 2]


def test_identity_matches_same_index():
    """AmsterTime query i matches database i."""
    ground_truth = identity_ground_truth(2)
    assert list(ground_truth[1]) == [1]


def test_utm_radius_uses_filename_fields():
    """UTM positives come from @ easting and northing fields."""
    db = ["@0@0@17@T@0@0@.jpg", "@100@0@17@T@0@0@.jpg"]
    queries = ["@10@0@17@T@0@0@.jpg"]
    ground_truth = utm_ground_truth(db, queries, 25.0)
    assert list(ground_truth[0]) == [0]


def test_haversine_radius_uses_lat_lon_fields():
    """pitts30k and MSLS keep the existing 25 m lat/lon protocol."""
    db = ["@0@0@17@T@40.4406@-79.9959@.jpg"]
    queries = ["@0@0@17@T@40.4406@-79.9959@.jpg"]
    ground_truth = haversine_ground_truth(db, queries, 25.0)
    assert list(ground_truth[0]) == [0]
    far = ["@0@0@17@T@41.0000@-79.9959@.jpg"]
    empty = haversine_ground_truth(db, far, 25.0)
    assert len(empty[0]) == 0
    assert isinstance(empty, np.ndarray)
