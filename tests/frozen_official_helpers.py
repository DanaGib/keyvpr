"""Fake encoders for the frozen official SALAD tests."""
import torch

from models.aggregators.salad import SALAD


class FakeDino(torch.nn.Module):
    """Return a fixed patch map and a distinct CLS token."""

    def forward(self, images):
        """Encode a batch with deterministic native-scale features."""
        gen = torch.Generator().manual_seed(0)
        patch = torch.randn(1, 768, 5, 5, generator=gen) * 5
        cls = torch.arange(768, dtype=torch.float32).unsqueeze(0) + 1
        return patch.expand(len(images), -1, -1, -1), cls.expand(len(images), -1)


def tiny_salad() -> SALAD:
    """Return a small SALAD head so Sinkhorn tests stay cheap."""
    torch.manual_seed(0)
    return SALAD(
        num_channels=768,
        num_clusters=2,
        cluster_dim=4,
        token_dim=3,
        dropout=0.0,
        use_predictor_head=False,
    ).eval()
