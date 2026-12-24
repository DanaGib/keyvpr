"""Masked Sinkhorn assignment for sparse SALAD tokens."""
import torch

from models.aggregators.salad import log_otp_solver


def masked_assignment(
    scores: torch.Tensor,
    mask: torch.Tensor,
    dustbin: torch.Tensor,
    num_clusters: int,
) -> torch.Tensor:
    """Assign valid tokens to clusters with masked Sinkhorn.

    Args:
        scores: Cluster scores ``[B, m, K]``.
        mask: Valid mask ``[B, K]``.
        dustbin: SALAD dustbin score.
        num_clusters: Cluster count ``m``.

    Returns:
        Assignment weights ``[B, m, K]``. Invalid columns are zero.
    """
    valid_count = mask.sum(dim=-1)
    if bool((valid_count <= num_clusters).any()):
        raise ValueError(
            "Sparse Sinkhorn requires more valid tokens than clusters; "
            "supplement short images before assignment."
        )
    return _sinkhorn_masked(scores.float(), mask, dustbin)


def _sinkhorn_masked(
    scores: torch.Tensor, mask: torch.Tensor, dustbin: torch.Tensor, num_iters: int = 3
) -> torch.Tensor:
    """Sinkhorn assignment that gives invalid columns essentially no mass."""
    batch, clusters, slots = scores.shape
    valid_count = mask.sum(dim=-1).to(dtype=scores.dtype)
    fill = -1e4
    masked_scores = scores.masked_fill(~mask.unsqueeze(1), fill)
    augmented = scores.new_empty(batch, clusters + 1, slots)
    augmented[:, :clusters] = masked_scores
    augmented[:, clusters] = dustbin
    augmented[:, clusters] = augmented[:, clusters].masked_fill(~mask, fill)

    norm = -torch.log(valid_count + clusters)
    log_a = norm[:, None].expand(batch, clusters + 1).contiguous().clone()
    log_a[:, -1] = log_a[:, -1] + torch.log(valid_count - clusters)
    log_b = torch.where(
        mask, norm[:, None].expand(batch, slots), scores.new_full((batch, slots), fill)
    )
    transported = log_otp_solver(log_a, log_b, augmented, num_iters=num_iters)
    probs = torch.exp(transported - norm[:, None, None])[:, :-1]
    return probs * mask.unsqueeze(1).to(probs.dtype)
