"""Sanity checks with real weights, run before the P1 sweep."""
from pathlib import Path

import numpy as np
import torch

from evalkit.cls_gem_parity import check_parity, require
from evalkit.cls_gem_reuse import DB_FILE, OLD_CACHE, cache_fits
from models.cls_gem import ClsGeM
from models.cls_gem_runs import REUSABLE, RUN_BY_NAME, RUNS
from models.cls_gem_tokens import append_cls, unit
from models.frozen_official_rows import select_gem_rows

MIN_COSINE = 0.99  # Allows for fp16 noise between two extractions.


def check_cls(dino, images: torch.Tensor) -> torch.Tensor:
    """Require CLS to equal the Hub model's ``x_norm_clstoken``."""
    with torch.no_grad():
        cls = dino(images)[1]
        expected = dino.model.forward_features(images)["x_norm_clstoken"]
    require(torch.allclose(cls, expected, atol=1e-5), "CLS is not x_norm_clstoken")
    return cls


def check_outputs(dino, superpoint, images: torch.Tensor) -> None:
    """Require frozen, finite, unit descriptors of the right width."""
    for run in RUNS:
        model = ClsGeM(run, dino, superpoint).to(images.device).train()
        frozen = not any(p.requires_grad for p in model.parameters())
        require(frozen and not any(m.training for m in model.modules()),
                f"{run.name}: not frozen in eval mode")
        out = model(images).float()
        require(out.shape == (len(images), run.dim), f"{run.name}: bad shape")
        require(bool(torch.isfinite(out).all()), f"{run.name}: non-finite output")
        norms = out.norm(dim=-1)
        require(torch.allclose(norms, torch.ones_like(norms), atol=1e-3),
                f"{run.name}: output is not unit length")


def check_pooling(dino, superpoint, images: torch.Tensor, cls: torch.Tensor) -> None:
    """Check CLS appending, ignored padding, and the zero-keypoint case."""
    model = ClsGeM(RUN_BY_NAME["P1_2_k1536"], dino, superpoint).to(images.device)
    patch = dino(images)[0]
    rows, mask = select_gem_rows("T2", 1536, images, patch, superpoint)
    tokens, valid = append_cls(rows, mask, cls)
    require(tokens.shape[1] == rows.shape[1] + 1, "CLS was not appended once")
    require(bool((valid.sum(1) == mask.sum(1) + 1).all()), "Mask was not extended")
    noisy = torch.where(valid[..., None], tokens, torch.full_like(tokens, 100.0))
    require(torch.allclose(model.gem(tokens, valid), model.gem(noisy, valid)),
            "Padded slots change the pooled output")
    empty = torch.zeros_like(mask)
    out = unit(model.gem(*append_cls(rows, empty, cls)))
    expected = unit(cls.float().clamp_min(model.gem.eps))
    require(torch.allclose(out, expected, atol=1e-4), "Bad zero-keypoint output")


def check_old_cache(dino, superpoint, images, dataset, name, root=OLD_CACHE) -> None:
    """Require agreement with descriptors cached by the earlier sweep."""
    for run_name in REUSABLE:
        run, cache_dir = RUN_BY_NAME[run_name], Path(root) / run_name / name
        if not cache_fits(cache_dir, dataset, run.dim):
            print(f"No usable old cache for {run_name}; its rows will be recomputed")
            continue
        cached = np.load(cache_dir / DB_FILE, mmap_mode="r")
        old = torch.from_numpy(np.array(cached[: len(images)]))
        model = ClsGeM(run, dino, superpoint).to(images.device)
        kind = images.device.type
        # Match the fp16 extraction that produced the cache on a GPU.
        with torch.inference_mode(), torch.autocast(
            kind, dtype=torch.float16, enabled=kind == "cuda"
        ):
            new = model(images)
        cosine = (new.float().cpu() * old).sum(dim=-1).min().item()
        print(f"{run_name}: lowest cosine with cached descriptors {cosine:.4f}")
        require(cosine >= MIN_COSINE, f"{run_name}: cached descriptors disagree")


def run_preflight(dino, superpoint, dataset, name: str, device, count: int = 4) -> None:
    """Run every check on the first ``count`` database images."""
    dino, superpoint = dino.to(device), superpoint.to(device)
    images = torch.stack([dataset[i][0] for i in range(count)]).to(device)
    with torch.no_grad():
        cls = check_cls(dino, images)
        check_outputs(dino, superpoint, images)
        check_pooling(dino, superpoint, images, cls)
        print("Matches reference:", " ".join(check_parity(dino, superpoint, images)))
    check_old_cache(dino, superpoint, images, dataset, name)
    print("Preflight passed")
