"""Per-dataset recall evaluation for the pretrained baselines.

One-stage models reuse the repo's shared descriptor extraction and recall code
unchanged. Two-stage models (SelaVPR) also report re-ranked recalls, so one run
yields both the global-retrieval and re-ranked numbers.
"""
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

from baselines.local_features import extract_global_and_local
from baselines.rerank import recalls_from_predictions, rerank_predictions
from utils.extraction import extract_descriptors
from utils.validation import get_validation_recalls

K_VALUES = [1, 5, 10, 20]


def _row(args, dataset_name: str, stage: str, recalls: Dict[int, float]) -> Dict:
    """Build one CSV row. The schema is identical for every model and stage."""
    row = {
        "run_name": args.run_name,
        "model": args.model,
        "dataset": dataset_name,
        # Avoid a comma so the column needs no CSV quoting.
        "image_size": "x".join(str(dim) for dim in args.image_size),
        "stage": stage,
    }
    row.update({f"R@{k}": round(recalls[k] * 100, 2) for k in K_VALUES})
    print(f"RECALLS {dataset_name} [{args.model}/{stage}] "
          + " ".join(f"R@{k}={recalls[k] * 100:.2f}" for k in K_VALUES))
    return row


def _search(db_desc: np.ndarray, q_desc: np.ndarray, k: int) -> np.ndarray:
    """Return the top-k database indices per query under L2 distance."""
    import faiss
    index = faiss.IndexFlatL2(db_desc.shape[1])
    index.add(np.ascontiguousarray(db_desc, dtype=np.float32))
    _, predictions = index.search(np.ascontiguousarray(q_desc, dtype=np.float32), k)
    return predictions


def evaluate_global(
    model, dataset, dataset_name: str, args, cache_dir: Path, db_cache: Dict,
    device: torch.device = torch.device("cuda"),
) -> Tuple[List[Dict], Dict]:
    """Evaluate a single-stage model using the shared extraction path.

    Returns:
        Tuple of (CSV rows, updated database descriptor cache).
    """
    db_desc, q_desc, all_desc, db_cache = extract_descriptors(
        model, device, dataset, args, cache_dir, db_cache
    )
    print(f"Descriptor dimension {all_desc.shape[1]}")
    recalls = get_validation_recalls(
        r_list=torch.from_numpy(db_desc),
        q_list=torch.from_numpy(q_desc),
        k_values=K_VALUES,
        gt=dataset.ground_truth,
        print_results=True,
        dataset_name=dataset_name,
        faiss_gpu=False,
    )
    return [_row(args, dataset_name, "global", recalls)], db_cache


def evaluate_two_stage(
    model, dataset, dataset_name: str, args, cache_dir: Path,
    device: torch.device = torch.device("cuda"),
) -> List[Dict]:
    """Evaluate a two-stage model, reporting recalls before and after re-ranking.

    The local feature store is deleted afterwards even on failure, since it
    reaches tens of GB per dataset.
    """
    global_desc, store, store_path = extract_global_and_local(
        model, dataset, device, args.batch_size, args.num_workers, cache_dir
    )
    try:
        num_db = dataset.num_references
        ground_truth = dataset.ground_truth
        # Clamp for the few datasets with fewer database images than candidates.
        num_candidates = min(args.rerank_num, num_db)
        predictions = _search(global_desc[:num_db], global_desc[num_db:], num_candidates)

        rows = [_row(args, dataset_name, "global",
                     recalls_from_predictions(predictions, ground_truth, K_VALUES))]
        reranked = rerank_predictions(
            predictions, store[num_db:], store[:num_db], device, args.rerank_chunk
        )
        rows.append(_row(args, dataset_name, "rerank",
                         recalls_from_predictions(reranked, ground_truth, K_VALUES)))
        return rows
    finally:
        del store
        store_path.unlink(missing_ok=True)
