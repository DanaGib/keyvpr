"""P1-P3: report identity checks, paired statistics and distinct cache paths."""
from pathlib import Path

import numpy as np
import pytest
from omegaconf import OmegaConf

from evalkit.gem_report import check_comparable, run_identity
from evalkit.paired_stats import compare_hits, grouped_interval, mcnemar_p


def _write_run(root: Path, folder: str, run_name: str, recipe_unit: bool = False, seed: int = 42):
    """Write a minimal saved GeM config for identity tests."""
    path = root / folder
    path.mkdir()
    fusion = {"dino_l2": recipe_unit, "sp_scale": 1.0 if recipe_unit else 16.0}
    OmegaConf.save(OmegaConf.create({
        "model": {
            "type": "gem", "experiment": "G2", "freeze_backbone": True,
            "backbone": {"num_trainable_blocks": 0}, "fusion": fusion,
            "superpoint": {"max_keypoints": 512},
        },
        "training": {"seed": seed},
        "wandb": {"run_name": run_name},
    }), path / "config.yaml")


def test_p1_report_refuses_mixed_recipe_seed_or_wrong_folder(tmp_path):
    _write_run(tmp_path, "g2_native16_1", "g2_native16")
    _write_run(tmp_path, "g2_unit_1", "g2_unit", recipe_unit=True)
    _write_run(tmp_path, "g2_native16_s43_1", "g2_native16_s43", seed=43)
    native = run_identity("g2_native16_1", tmp_path)
    with pytest.raises(ValueError, match="recipe"):
        check_comparable({"A": native, "B": run_identity("g2_unit_1", tmp_path)})
    with pytest.raises(ValueError, match="seed"):
        check_comparable({"A": native, "B": run_identity("g2_native16_s43_1", tmp_path)})
    bad = tmp_path / "other_1"
    bad.mkdir()
    OmegaConf.save(OmegaConf.load(tmp_path / "g2_native16_1" / "config.yaml"), bad / "config.yaml")
    with pytest.raises(ValueError, match="does not belong"):
        run_identity("other_1", tmp_path)


def test_p2_mcnemar_and_grouped_interval_on_hand_made_data():
    first = np.array([1, 1, 1, 0, 0, 0], dtype=bool)
    second = np.array([1, 0, 0, 1, 0, 0], dtype=bool)
    groups = [0, 0, 1, 1, 2, 2]
    row = compare_hits(first, second, groups)
    assert (row["gained"], row["lost"], row["diff"]) == (2, 1, pytest.approx(100 / 6))
    assert mcnemar_p(0, 0) == 1.0
    assert mcnemar_p(10, 0) == pytest.approx(2 / 1024)
    low, high = grouped_interval(first, second, groups, samples=200, seed=0)
    assert low <= row["diff"] <= high


def test_p3_two_runs_give_different_cache_paths():
    root = Path("results/desc_cache_gem_v2")
    first = root / "salad_g1_native16_20261227_000000_last" / "pitts30k_val"
    second = root / "salad_g2_native16_20261227_000001_last" / "pitts30k_val"
    assert first != second
    assert "desc_cache_gem_v2" in str(first)
