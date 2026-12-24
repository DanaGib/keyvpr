"""MagicLeap SuperPoint network with raw descriptor outputs."""
from typing import Tuple

import torch
import torch.nn as nn

DESC_DIM = 256


class SuperPointNet(nn.Module):
    """Shared encoder with detector and descriptor heads.

    Descriptor maps are returned unnormalized. Callers sample first and
    L2-normalize afterwards, matching ReACE ``SuperPointNet.forward``.
    """

    def __init__(self) -> None:
        super().__init__()
        self.relu = nn.ReLU(inplace=True)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.conv1a = nn.Conv2d(1, 64, 3, padding=1)
        self.conv1b = nn.Conv2d(64, 64, 3, padding=1)
        self.conv2a = nn.Conv2d(64, 64, 3, padding=1)
        self.conv2b = nn.Conv2d(64, 64, 3, padding=1)
        self.conv3a = nn.Conv2d(64, 128, 3, padding=1)
        self.conv3b = nn.Conv2d(128, 128, 3, padding=1)
        self.conv4a = nn.Conv2d(128, 128, 3, padding=1)
        self.conv4b = nn.Conv2d(128, 128, 3, padding=1)
        self.convPa = nn.Conv2d(128, 256, 3, padding=1)
        self.convPb = nn.Conv2d(256, 65, 1)
        self.convDa = nn.Conv2d(128, 256, 3, padding=1)
        self.convDb = nn.Conv2d(256, DESC_DIM, 1)

    def forward(self, gray: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return detector logits and raw coarse descriptors.

        Args:
            gray: Grayscale images ``[B, 1, H, W]`` in ``[0, 1]``.

        Returns:
            Tuple of detector logits and descriptor map.
        """
        x = self.pool(self.relu(self.conv1b(self.relu(self.conv1a(gray)))))
        x = self.pool(self.relu(self.conv2b(self.relu(self.conv2a(x)))))
        x = self.pool(self.relu(self.conv3b(self.relu(self.conv3a(x)))))
        x = self.relu(self.conv4b(self.relu(self.conv4a(x))))
        semi = self.convPb(self.relu(self.convPa(x)))
        desc = self.convDb(self.relu(self.convDa(x)))
        return semi, desc
