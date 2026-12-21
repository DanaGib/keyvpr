"""FAISS IndexFlatIP retrieval timing on synthetic L2-normalised vectors."""
import time
from typing import List, Tuple

import numpy as np

from compare.constants import K_RETRIEVE

N_QUERIES = 32
ADD_CHUNK = 50_000
FALLBACK_NS: List[int] = [10_000, 50_000, 100_000, 250_000]


def unit_vectors(n: int, dim: int, rng: np.random.Generator) -> np.ndarray:
    """Sample ``n`` unit-length float32 vectors of width ``dim``."""
    raw = rng.standard_normal((n, dim)).astype(np.float32)
    norms = np.linalg.norm(raw, axis=1, keepdims=True).clip(min=1e-12)
    return np.ascontiguousarray(raw / norms)


def time_index_flat(dim: int, n: int, k: int = K_RETRIEVE) -> float:
    """Build an exact IP index of size ``n`` and time ``N_QUERIES`` searches.

    Args:
        dim: Descriptor width.
        n: Number of database vectors.
        k: Neighbours requested per query.

    Returns:
        Mean milliseconds per query.
    """
    import faiss

    rng = np.random.default_rng(0)
    index = faiss.IndexFlatIP(dim)
    remaining = n
    while remaining > 0:
        chunk = min(ADD_CHUNK, remaining)
        index.add(unit_vectors(chunk, dim, rng))
        remaining -= chunk
    queries = unit_vectors(N_QUERIES, dim, rng)
    index.search(queries[:1], k)
    t0 = time.perf_counter()
    index.search(queries, k)
    return (time.perf_counter() - t0) / N_QUERIES * 1000.0


def _is_oom(exc: BaseException) -> bool:
    """True when FAISS or the allocator ran out of memory."""
    if isinstance(exc, (MemoryError, OSError)):
        return True
    text = str(exc).lower()
    return any(token in text for token in ("alloc", "out of memory", "oom"))


def time_retrieve(dim: int, n: int) -> Tuple[float, str]:
    """Time exact FAISS search, extrapolating linearly if ``n`` does not fit.

    Retrieval time scales as ``O(N * d)``. On OOM (typical for CricaVPR at
    N=1M) the largest successful fallback N is scaled up.

    Args:
        dim: Descriptor width.
        n: Target database size.

    Returns:
        ``(ms_per_query, note)`` where note is ``measured`` or
        ``extrapolated_from_<N>``.
    """
    try:
        return time_index_flat(dim, n), "measured"
    except Exception as exc:
        if n <= FALLBACK_NS[0] or not _is_oom(exc):
            raise
        last_error = exc
    for probe in reversed(FALLBACK_NS):
        if probe >= n:
            continue
        try:
            ms = time_index_flat(dim, probe)
            return ms * (n / probe), f"extrapolated_from_{probe}"
        except Exception as exc:
            if not _is_oom(exc):
                raise
            continue
    raise last_error
