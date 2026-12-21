"""Two-stage re-ranking of retrieval candidates using SelaVPR local features.

The scoring rule reproduces SelaVPR's `local_matching.local_sim` in evaluation
mode: a candidate is scored by the number of mutual nearest neighbours between
its local feature grid and the query's. Their module is reimplemented rather
than imported because it pulls in OpenCV at import time for code evaluation
never reaches, and because scoring candidates as a batch instead of in a Python
loop is far faster.
"""
from typing import Dict, List, Sequence

import numpy as np
import torch
from tqdm import tqdm


def mutual_nn_scores(
    query_local: torch.Tensor, candidate_local: torch.Tensor, chunk_size: int = 25
) -> torch.Tensor:
    """Count mutual nearest neighbours between a query and each candidate.

    Args:
        query_local: (L, C) L2-normalised local features for one query.
        candidate_local: (N, L, C) local features for N candidates.
        chunk_size: Candidates per matmul. The similarity tensor is
            (chunk, L, L), so this bounds peak memory.

    Returns:
        (N,) tensor of match counts; higher is a better match.
    """
    num_candidates = candidate_local.shape[0]
    scores = torch.zeros(num_candidates, device=query_local.device)
    patch_ids = torch.arange(query_local.shape[0], device=query_local.device)

    for start in range(0, num_candidates, chunk_size):
        chunk = candidate_local[start : start + chunk_size]
        sim = chunk @ query_local.T                       # (n, L_cand, L_query)
        best_cand = sim.argmax(dim=1)                     # (n, L_query)
        best_query = sim.argmax(dim=2)                    # (n, L_cand)
        rows = torch.arange(chunk.shape[0], device=sim.device).unsqueeze(1)
        # A query patch counts only if the candidate patch it prefers prefers it back.
        count = (best_query[rows, best_cand] == patch_ids).sum(dim=1)
        # Upstream treats a candidate with exactly one mutual match as scoring
        # zero (its `len(idx1.shape) < 1` branch fires on the squeezed scalar).
        # Preserved so rankings match the reference implementation.
        scores[start : start + chunk.shape[0]] = torch.where(
            count == 1, torch.zeros_like(count), count
        ).float()

    return scores


def rerank_predictions(
    predictions: np.ndarray,
    query_local: Sequence,
    db_local: Sequence,
    device: torch.device,
    chunk_size: int = 25,
) -> np.ndarray:
    """Reorder each query's candidate list by local feature match count.

    Args:
        predictions: (num_queries, num_candidates) database indices from the
            global retrieval stage, best-first.
        query_local: Indexable store of query local features, (L_h, L_w, C) each.
        db_local: Indexable store of database local features.
        device: Device to score on.
        chunk_size: Forwarded to mutual_nn_scores.

    Returns:
        Array shaped like predictions, reordered per query.
    """
    channels = np.asarray(query_local[0]).shape[-1]
    reranked = np.empty_like(predictions)
    for query_idx, candidates in enumerate(tqdm(predictions, desc="Re-ranking")):
        query_feat = torch.from_numpy(np.asarray(query_local[query_idx]))
        query_feat = query_feat.to(device).float().view(-1, channels)
        cand_feat = torch.from_numpy(np.asarray(db_local[candidates]))
        cand_feat = cand_feat.to(device).float().view(len(candidates), -1, channels)
        scores = mutual_nn_scores(query_feat, cand_feat, chunk_size).cpu().numpy()
        # Ascending argsort reversed, matching upstream's tie-breaking.
        reranked[query_idx] = candidates[scores.argsort()[::-1]]

    return reranked


def recalls_from_predictions(
    predictions: np.ndarray, ground_truth: Sequence, k_values: List[int]
) -> Dict[int, float]:
    """Recall@K from a ranked candidate list, matching utils.validation.

    A query is correct at K if any ground-truth positive is in the first K.
    """
    correct_at_k = np.zeros(len(k_values))
    for query_idx, pred in enumerate(predictions):
        for i, k in enumerate(k_values):
            if np.any(np.in1d(pred[:k], ground_truth[query_idx])):
                correct_at_k[i:] += 1
                break
    return dict(zip(k_values, correct_at_k / len(predictions)))
