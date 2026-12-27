"""Path resolution and missing-folder errors."""
from pathlib import Path

import pytest

from dataloaders.paths import datasets_root, index_root, require_dir, require_file


def test_datasets_root_honors_env(monkeypatch, tmp_path):
    """DATASETS_ROOT overrides the shared default."""
    monkeypatch.setenv("DATASETS_ROOT", str(tmp_path))
    assert datasets_root() == tmp_path


def test_index_root_honors_env(monkeypatch, tmp_path):
    """VPR_INDEX_PATH overrides the repo datasets folder."""
    monkeypatch.setenv("VPR_INDEX_PATH", str(tmp_path))
    assert index_root() == tmp_path


def test_require_dir_names_the_env_var(tmp_path):
    """Missing folders fail with the override variable name."""
    missing = tmp_path / "nope"
    with pytest.raises(FileNotFoundError, match="PITTS_PATH"):
        require_dir(missing, "PITTS_PATH")


def test_require_file_names_the_env_var(tmp_path):
    """Missing index files fail with the override variable name."""
    missing = tmp_path / "gt.npy"
    with pytest.raises(FileNotFoundError, match="VPR_INDEX_PATH"):
        require_file(missing, "VPR_INDEX_PATH")


def test_canonical_pitts30k_split_is_preferred(monkeypatch, tmp_path):
    """A Berton pitts30k tree is used before the local compatibility path."""
    split = tmp_path / "pitts30k" / "images" / "val"
    (split / "database").mkdir(parents=True)
    (split / "queries").mkdir()
    monkeypatch.setenv("DATASETS_ROOT", str(tmp_path))
    monkeypatch.delenv("PITTS_PATH", raising=False)
    from dataloaders.dataset_roots import pitts30k_split

    db_dir, q_dir = pitts30k_split("val")
    assert db_dir == split / "database"
    assert q_dir == split / "queries"


def test_pitts30k_falls_back_when_canonical_tree_is_missing(monkeypatch, tmp_path):
    """An unformatted DATASETS_ROOT/pitts30k tree falls back to the local split."""
    (tmp_path / "pitts30k" / "orig").mkdir(parents=True)
    monkeypatch.setenv("DATASETS_ROOT", str(tmp_path))
    monkeypatch.delenv("PITTS_PATH", raising=False)
    from dataloaders.dataset_roots import pitts30k_split

    db_dir, q_dir = pitts30k_split("val")
    local = Path("/home/eng/giborda/delavpr/datasets/pitts30k/val")
    assert db_dir == local / "database"
    assert q_dir == local / "queries"


def test_pitts30k_split_uses_override(monkeypatch, tmp_path):
    """PITTS_PATH selects the pitts30k split folders."""
    split = tmp_path / "val"
    (split / "database").mkdir(parents=True)
    (split / "queries").mkdir()
    monkeypatch.setenv("PITTS_PATH", str(tmp_path))
    from dataloaders.dataset_roots import pitts30k_split

    db_dir, q_dir = pitts30k_split("val")
    assert db_dir == Path(tmp_path) / "val" / "database"
    assert q_dir == Path(tmp_path) / "val" / "queries"
