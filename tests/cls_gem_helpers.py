"""Fake encoders and a tiny dataset for the P1 CLS tests."""
import numpy as np
import torch

from models.cls_gem import ClsGeM
from models.cls_gem_runs import RUN_BY_NAME
from models.superpoint import SuperPointFrontend


def _seed(image: torch.Tensor) -> torch.Generator:
    """Return a generator fixed by one image's content."""
    return torch.Generator().manual_seed(int(abs(image.flatten()[0].item()) * 1000))


class SignedDino(torch.nn.Module):
    """Per-image native-scale features with negative CLS values."""

    def __init__(self, patch_scale: float = 5.0) -> None:
        """Store the patch scale and one parameter that must be frozen."""
        super().__init__()
        self.patch_scale = patch_scale
        self.weight = torch.nn.Parameter(torch.ones(1))

    def forward(self, images):
        """Return patches ``[B, 768, 5, 5]`` and CLS ``[B, 768]``."""
        patches, tokens = [], []
        for image in images:
            gen = _seed(image)
            tokens.append(torch.randn(768, generator=gen) * 2)
            patches.append(torch.randn(768, 5, 5, generator=gen) * self.patch_scale)
        return torch.stack(patches), torch.stack(tokens)


def detector(counts=None, slots: int = 1536) -> SuperPointFrontend:
    """Return a detector whose output depends only on each image.

    ``counts`` fixes the valid count per batch position. Without it the count
    is derived from the image.
    """
    def detect(gray):
        points, masks = [], []
        for index, image in enumerate(gray):
            gen = _seed(image)
            points.append(torch.randint(4, 60, (slots, 2), generator=gen).float())
            count = int(torch.randint(50, 400, (1,), generator=gen))
            count = count if counts is None else counts[index]
            masks.append(torch.arange(slots) < count)
        points, mask = torch.stack(points), torch.stack(masks)
        desc = torch.zeros(len(gray), slots, 1)
        return points * mask[..., None], desc, mask

    return SuperPointFrontend(load_weights=False, detector=detect)


def build(name: str, dino=None, superpoint=None) -> ClsGeM:
    """Build one named configuration on fake encoders."""
    return ClsGeM(RUN_BY_NAME[name], dino or SignedDino(), superpoint or detector())


class TinyDataset(torch.utils.data.Dataset):
    """Four database and two query images with identity ground truth."""

    def __init__(self, db: str = "db", query_seed: int = 1) -> None:
        """Datasets with the same ``db`` share database images."""
        gen = torch.Generator().manual_seed(0)
        self.images = list(torch.rand(4, 3, 70, 70, generator=gen))
        gen.manual_seed(query_seed)
        self.images += list(torch.rand(2, 3, 70, 70, generator=gen))
        self.dbImages = [f"{db}/{i}" for i in range(4)]
        self.num_references, self.num_queries = 4, 2
        self.ground_truth = [np.array([0]), np.array([1])]

    def __len__(self) -> int:
        """Return the number of images."""
        return len(self.images)

    def __getitem__(self, index: int):
        """Return one image and its index."""
        return self.images[index], index
