"""Rank-1 gains, harms, and recoveries against a reference ranking."""
from typing import Dict, Iterable, Sequence

import numpy as np


def first_positive_ranks(predictions: np.ndarray, ground_truth: Sequence) -> np.ndarray:
    """Return the 1-based rank of the first positive, or ``k+1`` if absent."""
    ranks = np.full(len(predictions), predictions.shape[1] + 1, dtype=np.int32)
    for i, pred in enumerate(predictions):
        positives = set(np.asarray(ground_truth[i]).tolist())
        for rank, idx in enumerate(pred, start=1):
            if int(idx) in positives:
                ranks[i] = rank
                break
    return ranks


def compare_rankings(
    baseline_ranks: np.ndarray, candidate_ranks: np.ndarray
) -> Dict[str, int]:
    """Count rank-1 gains, harms, and recoveries from ranks 2-20 or beyond 20."""
    base_hit = baseline_ranks == 1
    cand_hit = candidate_ranks == 1
    recovered_2_20 = (~base_hit) & cand_hit & (baseline_ranks <= 20)
    recovered_beyond = (~base_hit) & cand_hit & (baseline_ranks > 20)
    return {
        "rank1_gains": int((~base_hit & cand_hit).sum()),
        "rank1_harms": int((base_hit & ~cand_hit).sum()),
        "recovered_from_2_20": int(recovered_2_20.sum()),
        "recovered_from_beyond_20": int(recovered_beyond.sum()),
        "queries": int(len(baseline_ranks)),
    }


def rankings_from_descriptors(
    db_desc: np.ndarray, q_desc: np.ndarray, k: int = 20
) -> np.ndarray:
    """Return top-k database indices from one full-database L2 search."""
    import faiss

    index = faiss.IndexFlatL2(db_desc.shape[1])
    index.add(np.ascontiguousarray(db_desc, dtype=np.float32))
    _, predictions = index.search(np.ascontiguousarray(q_desc, dtype=np.float32), k)
    return predictions
