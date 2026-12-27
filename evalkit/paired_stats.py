"""Paired Recall@1 statistics: McNemar's test and a grouped bootstrap."""
from typing import Dict, Sequence, Tuple

import numpy as np
from scipy.stats import binomtest


def mcnemar_p(gains: int, harms: int) -> float:
    """Return the exact two-sided McNemar p-value for paired rank-1 outcomes."""
    changed = gains + harms
    return 1.0 if changed == 0 else float(binomtest(gains, changed, 0.5).pvalue)


def grouped_interval(
    first_hits: np.ndarray,
    second_hits: np.ndarray,
    groups: Sequence,
    samples: int = 2000,
    seed: int = 0,
) -> Tuple[float, float]:
    """Return a 95% interval for the R@1 difference, resampling whole groups.

    Pitts30k queries come in 24 views of one location that succeed or fail
    together, so the resampling unit is the location, not the query.

    Args:
        first_hits: Rank-1 success of the first run, one per query.
        second_hits: Rank-1 success of the second run.
        groups: Location id of each query.
        samples: Number of bootstrap resamples.
        seed: Random seed of the resampling.

    Returns:
        Lower and upper bounds of the difference in Recall@1 points.
    """
    _, index = np.unique(np.asarray(groups), return_inverse=True)
    diff = np.asarray(first_hits, float) - np.asarray(second_hits, float)
    sums = np.bincount(index, weights=diff)
    sizes = np.bincount(index)
    picks = np.random.default_rng(seed).integers(0, len(sums), (samples, len(sums)))
    deltas = 100.0 * sums[picks].sum(axis=1) / sizes[picks].sum(axis=1)
    low, high = np.percentile(deltas, [2.5, 97.5])
    return float(low), float(high)


def compare_hits(
    first_hits: np.ndarray, second_hits: np.ndarray, groups: Sequence
) -> Dict[str, float]:
    """Return gains, losses, the difference, McNemar p and the grouped interval."""
    first_hits, second_hits = np.asarray(first_hits, bool), np.asarray(second_hits, bool)
    gains = int((first_hits & ~second_hits).sum())
    harms = int((~first_hits & second_hits).sum())
    low, high = grouped_interval(first_hits, second_hits, groups)
    return {
        "diff": 100.0 * (gains - harms) / len(first_hits),
        "gained": gains,
        "lost": harms,
        "p": mcnemar_p(gains, harms),
        "ci_low": low,
        "ci_high": high,
    }
