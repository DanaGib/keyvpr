"""Path resolvers for the remaining evaluation and training datasets."""
from pathlib import Path
from typing import Tuple

from dataloaders.paths import datasets_root, env_path, first_existing
from dataloaders.split_paths import berton_root, resolve_split


def amstertime_split() -> Tuple[Path, Path]:
    """Return AmsterTime test database and query folders."""
    return resolve_split(
        "AMSTERTIME_PATH",
        berton_root("amstertime", "test"),
        [datasets_root() / "amstertime" / "test"],
        env_split="test",
    )


def svox_split(query_folder: str = "queries") -> Tuple[Path, Path]:
    """Return SVOX gallery and query folders."""
    return resolve_split(
        "SVOX_PATH",
        datasets_root() / "svox" / "images" / "test",
        [],
        db_name="gallery",
        q_name=query_folder,
        env_split="test",
    )


def baidu_split() -> Tuple[Path, Path]:
    """Return the Berton Baidu test split folders."""
    return resolve_split("BAIDU_PATH", berton_root("baidu", "test"), [])


def baidu_original_root() -> Path:
    """Return the official Baidu IDL image root."""
    default = Path("/home/eng/giborda/delavpr/salad/datasets/baidu_original/raw")
    return env_path("BAIDU_ORIGINAL_PATH", default)


def hawkins_root() -> Path:
    """Return the Hawkins long-corridor root."""
    return env_path(
        "HAWKINS_PATH", datasets_root() / "hawkins" / "hawkins_long_corridor"
    )


def laurel_root() -> Path:
    """Return the Laurel Caverns root."""
    return env_path(
        "LAUREL_PATH", datasets_root() / "laurel_caverns" / "laurel_caverns"
    )


def aerialvl_root() -> Path:
    """Return the AerialVL VPR image root."""
    return env_path(
        "AERIALVL_PATH", datasets_root() / "AerialVL" / "images" / "VPR"
    )


def gsv_cities_root() -> Path:
    """Return the GSV-Cities training root."""
    default = first_existing(
        datasets_root() / "gsv_cities",
        Path("/home/eng/giborda/delavpr/datasets/gsv_cities"),
    ) or datasets_root() / "gsv_cities"
    return env_path("GSVCITIES_PATH", default)
