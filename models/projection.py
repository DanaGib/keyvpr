"""Pointwise projection from fused tokens onto the SALAD channel width."""
import torch
import torch.nn as nn


class TokenProjection(nn.Module):
    """Apply one shared linear map to every token row.

    Args:
        in_dim: Input channel width.
        out_dim: Output channel width.
        identity_if_square: If True and dims match, initialize as identity.
    """

    def __init__(
        self, in_dim: int, out_dim: int, identity_if_square: bool = False
    ) -> None:
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim)
        if identity_if_square and in_dim == out_dim:
            nn.init.eye_(self.linear.weight)
            nn.init.zeros_(self.linear.bias)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """Project ``[B, K, C_in]`` or ``[B, C_in, H, W]`` tokens."""
        if tokens.dim() == 4:
            batch, channels, height, width = tokens.shape
            flat = tokens.permute(0, 2, 3, 1).reshape(batch, height * width, channels)
            proj = self.linear(flat)
            return proj.reshape(batch, height, width, -1).permute(0, 3, 1, 2)
        return self.linear(tokens)
