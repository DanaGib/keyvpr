"""Tiny retrieval diagnostics with a known nearest neighbour."""
import numpy as np

from evalkit.rank_report import (
    compare_rankings,
    first_positive_ranks,
    rankings_from_descriptors,
)


def test_known_nearest_neighbour_and_rank_gains():
    db = np.eye(3, dtype=np.float32)
    queries = np.array([[0.9, 0.1, 0.0], [0.0, 0.2, 0.8]], dtype=np.float32)
    pred = rankings_from_descriptors(db, queries, k=3)
    assert pred[0, 0] == 0
    assert pred[1, 0] == 2
    gt = [np.array([0]), np.array([1])]
    ranks = first_positive_ranks(pred, gt)
    assert ranks[0] == 1
    baseline = np.array([3, 1])
    stats = compare_rankings(baseline, ranks)
    assert stats["rank1_gains"] == 1
    assert stats["recovered_from_2_20"] == 1
