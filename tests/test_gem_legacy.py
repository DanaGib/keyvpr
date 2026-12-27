"""C3: a historical G2 checkpoint still matches its cached descriptors."""
import os
from pathlib import Path

import numpy as np
import pytest
import torch

from evalkit.datasets import get_val_dataset
from evalkit.salad_ckpt import load_salad_checkpoint

RUN = os.environ.get("GEM_LEGACY_RUN", "")
CACHE = Path("results/desc_cache_gem") / f"salad_{RUN}_last" / "pitts30k_val"


@pytest.mark.skipif(not RUN, reason="GEM_LEGACY_RUN not set")
def test_c3_legacy_cache_matches_historical_g2():
    ckpt = Path("logs/checkpoints") / RUN / "last.ckpt"
    cached = np.load(CACHE / "database_descriptors.npy")[:64]
    dataset, _, _, _ = get_val_dataset("pitts30k_val", (322, 322))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_salad_checkpoint(str(ckpt), device)
    images = torch.stack([dataset[i][0] for i in range(64)]).to(device)
    with torch.inference_mode():
        with torch.autocast(device_type=device, dtype=torch.float16, enabled=device == "cuda"):
            encoded = torch.cat([model(images[i:i + 8]) for i in range(0, 64, 8)]).float().cpu().numpy()
    assert np.max(np.abs(encoded - cached)) < 2e-2
