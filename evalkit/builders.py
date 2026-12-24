"""Registry of validation dataset constructors."""
from evalkit.folder_builders import (
    build_msls,
    build_nordland,
    build_pitts250k,
    build_pitts30k,
    build_sped,
)
from evalkit.folder_builders_extra import build_amstertime, build_baidu, build_svox


def _special(name, transform, baidu_original_threshold):
    """Construct a dataset whose labels are not UTM filenames."""
    if name == "msls_challenge_test":
        from dataloaders.val.MSLSChallengeTestDataset import MSLSChallengeTest
        return MSLSChallengeTest(input_transform=transform)
    if name == "msls_test":
        from dataloaders.val.MapillaryTestDataset import MSLSTest
        return MSLSTest(input_transform=transform)
    if name == "baidu_original":
        from dataloaders.val.baidu_original_dataloader import BaiduOriginalDataset
        return BaiduOriginalDataset(
            input_transform=transform, threshold_m=baidu_original_threshold
        )
    if name == "hawkins":
        from dataloaders.val.HawkinsDataset import HawkinsDataset
        return HawkinsDataset(input_transform=transform)
    if name == "laurel_caverns":
        from dataloaders.val.LaurelCavernsDataset import LaurelCavernsDataset
        return LaurelCavernsDataset(input_transform=transform)
    if name == "aerialvl":
        from dataloaders.val.AerialVLDataset import AerialVLDataset
        return AerialVLDataset(input_transform=transform)
    raise ValueError(f"Unknown dataset: {name}")


REGISTRY = {
    "nordland": lambda t, b, o: build_nordland(t),
    "msls_challenge_test": lambda t, b, o: _special("msls_challenge_test", t, o),
    "msls_blur": lambda t, b, o: build_msls(t, "query_blur"),
    "msls_weather": lambda t, b, o: build_msls(t, "query_snow"),
    "msls_test": lambda t, b, o: _special("msls_test", t, o),
    "msls": lambda t, b, o: build_msls(t),
    "msls_val": lambda t, b, o: build_msls(t),
    "pitts30k_test": lambda t, b, o: build_pitts30k("test", t),
    "pitts30k_val": lambda t, b, o: build_pitts30k("val", t),
    "pitts250k_test": lambda t, b, o: build_pitts250k(t),
    "amstertime": lambda t, b, o: build_amstertime(t),
    "sped": lambda t, b, o: build_sped(t),
    "svox": lambda t, b, o: build_svox(t),
    "svox_robotcar_sun": lambda t, b, o: build_svox(t, "queries_sun"),
    "svox_robotcar_snow": lambda t, b, o: build_svox(t, "queries_snow"),
    "svox_robotcar_rain": lambda t, b, o: build_svox(t, "queries_rain"),
    "svox_robotcar_night": lambda t, b, o: build_svox(t, "queries_night"),
    "svox_robotcar_overcast": lambda t, b, o: build_svox(t, "queries_overcast"),
    "baidu_original": lambda t, b, o: _special("baidu_original", t, o),
    "baidu": lambda t, b, o: build_baidu(t, b),
    "hawkins": lambda t, b, o: _special("hawkins", t, o),
    "laurel_caverns": lambda t, b, o: _special("laurel_caverns", t, o),
    "aerialvl": lambda t, b, o: _special("aerialvl", t, o),
}


def build_dataset(name, transform, baidu_threshold, baidu_original_threshold):
    """Return the dataset instance for a dataset name.

    Args:
        name: Dataset key. Matching is case-insensitive.
        transform: Transform applied to each image.
        baidu_threshold: Positive radius in metres for the Berton Baidu split.
        baidu_original_threshold: Positive radius in metres for the IDL split.

    Returns:
        A dataset with num_references, num_queries, and ground_truth.

    Raises:
        ValueError: If ``name`` is not a known dataset.
    """
    key = name.lower()
    if key not in REGISTRY:
        raise ValueError(f"Unknown dataset: {name}")
    return REGISTRY[key](transform, baidu_threshold, baidu_original_threshold)
