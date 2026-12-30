"""Builders for the P1 evaluation tests."""
import numpy as np
import torch

from evalkit.cls_gem_eval import RunContext
from evalkit.cls_gem_reuse import DB_FILE, QUERY_FILE
from tests.cls_gem_helpers import build, detector


def context(tmp_path, name: str) -> RunContext:
    """Return a CPU context whose files all live under ``tmp_path``."""
    frontend = detector()
    return RunContext(
        build(name, superpoint=frontend), frontend, torch.device("cpu"), 1.5,
        tmp_path / "cache", tmp_path / "old.csv", tmp_path / "old",
        batch_size=3, num_workers=0,
    )


def write_old(tmp_path, line: str, run: str = "T2_k256", num_db: int = 4) -> None:
    """Write one earlier result row and its cached descriptors."""
    header = "trial,max_keypoints,dataset,R@1,R@5,R@10,R@20\n"
    (tmp_path / "old.csv").write_text(header + line + "\n")
    folder = tmp_path / "old" / run / "MSLS"
    folder.mkdir(parents=True, exist_ok=True)
    np.save(folder / DB_FILE, np.zeros((num_db, 768), np.float32))
    np.save(folder / QUERY_FILE, np.zeros((2, 768), np.float32))


def count_calls(model) -> list:
    """Record the size of every batch the model encodes."""
    sizes = []
    model.register_forward_hook(lambda _m, inputs, _o: sizes.append(len(inputs[0])))
    return sizes
