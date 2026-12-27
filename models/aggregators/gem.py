"""Generalized-mean (GeM) pooling over a masked set of tokens."""
import torch
import torch.nn as nn


class MaskedGeM(nn.Module):
    """Pool ``[B, K, C]`` tokens to ``[B, C]`` with a learnable exponent.

    ``p = 1`` is the mean of the clamped tokens and large ``p`` approaches the
    maximum. Slots whose mask is False do not contribute.

    Args:
        p_init: Initial exponent.
        eps: Lower clamp applied to every activation.
    """

    def __init__(self, p_init: float = 3.0, eps: float = 1e-6) -> None:
        super().__init__()
        self.p = nn.Parameter(torch.tensor(float(p_init)))
        self.eps = float(eps)

    def forward(self, tokens: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Pool the valid tokens of each image.

        Args:
            tokens: Token rows ``[B, K, C]``.
            mask: Valid-token mask ``[B, K]``.

        Returns:
            Pooled float32 features ``[B, C]``. An image without valid tokens
            returns ``eps`` in every channel.
        """
        # Small activations cubed underflow in fp16, so autocast is disabled.
        with torch.autocast(device_type=tokens.device.type, enabled=False):
            # Above about 6.3 the zero-token floor eps**p underflows in float32.
            p = self.p.float().clamp(1.0, 6.0)
            powered = tokens.float().clamp_min(self.eps).pow(p)
            weights = mask.unsqueeze(-1).to(powered.dtype)
            count = weights.sum(dim=1).clamp_min(1.0)
            mean = (powered * weights).sum(dim=1) / count
            # The floor keeps the root differentiable when no token is valid.
            floor = self.eps ** float(p.detach())
            return mean.clamp_min(floor).pow(1.0 / p)
