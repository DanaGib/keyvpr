"""Path resolvers for the remaining evaluation and training datasets."""
from pathlib import Path

from dataloaders.paths import datasets_root, env_path, first_existing


def amstertime_root() -> Path:
    """Return the AmsterTime dataset root."""
    default = first_existing(
        Path("/home/eng/giborda/delavpr/datasets/amstertime"),
        datasets_root() / "amstertime",
    ) or Path("/home/eng/giborda/delavpr/datasets/amstertime")
    return env_path("AMSTERTIME_PATH", default)


def svox_root() -> Path:
    """Return the SVOX images root that contains ``test/``."""
    default = first_existing(
        Path("/home/eng/giborda/delavpr/datasets/SVOX/svox/images"),
        datasets_root() / "svox" / "images",
    ) or Path("/home/eng/giborda/delavpr/datasets/SVOX/svox/images")
    return env_path("SVOX_PATH", default)


def baidu_root() -> Path:
    """Return the Berton Baidu test split root."""
    return env_path("BAIDU_PATH", datasets_root() / "baidu" / "images" / "test")


def baidu_original_root() -> Path:
    """Return the official Baidu IDL image root."""
    default = Path("/home/eng/giborda/delavpr/salad/datasets/baidu_original/raw")
    return env_path("BAIDU_ORIGINAL_PATH", default)


def hawkins_root() -> Path:
    """Return the Hawkins long-corridor root."""
    default = datasets_root() / "hawkins" / "hawkins_long_corridor"
    return env_path("HAWKINS_PATH", default)


def laurel_root() -> Path:
    """Return the Laurel Caverns root."""
    default = datasets_root() / "laurel_caverns" / "laurel_caverns"
    return env_path("LAUREL_PATH", default)


def aerialvl_root() -> Path:
    """Return the AerialVL VPR image root."""
    return env_path(
        "AERIALVL_PATH", datasets_root() / "AerialVL" / "images" / "VPR"
    )


def gsv_cities_root() -> Path:
    """Return the GSV-Cities training root."""
    default = Path("/home/eng/giborda/delavpr/datasets/gsv_cities")
    return env_path("GSVCITIES_PATH", default)
