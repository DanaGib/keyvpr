"""Lazy constructors for the validation datasets KeyVPR evaluates."""


def build_dataset(name, transform, baidu_threshold, baidu_original_threshold):
    """Return the dataset instance for a lowercase dataset name.

    Args:
        name: Lowercase dataset key.
        transform: Transform applied to each image.
        baidu_threshold: Positive radius in metres for the Berton Baidu split.
        baidu_original_threshold: Positive radius in metres for the IDL split.

    Returns:
        A dataset with num_references, num_queries, and ground_truth.

    Raises:
        ValueError: If ``name`` is not a known dataset.
    """
    if name == "nordland":
        from dataloaders.val.NordlandDataset import NordlandDataset
        return NordlandDataset(input_transform=transform)
    if name == "msls_challenge_test":
        from dataloaders.val.MSLSChallengeTestDataset import MSLSChallengeTest
        return MSLSChallengeTest(input_transform=transform)
    if name == "msls_blur":
        from dataloaders.val.MapillaryDataset import MSLS
        return MSLS(input_transform=transform, query_dir="query_blur")
    if name == "msls_weather":
        from dataloaders.val.MapillaryDataset import MSLS
        return MSLS(input_transform=transform, query_dir="query_snow")
    if "msls_test" in name:
        from dataloaders.val.MapillaryTestDataset import MSLSTest
        return MSLSTest(input_transform=transform)
    if "msls" in name:
        from dataloaders.val.MapillaryDataset import MSLS
        return MSLS(input_transform=transform)
    if name in ("pitts30k_test", "pitts30k_val"):
        from dataloaders.val.Pitts30kDataset import Pitts30kDataset
        return Pitts30kDataset(which_ds=name, input_transform=transform)
    if "pitts" in name:
        from dataloaders.val.PittsburghDataset import PittsburghDataset
        return PittsburghDataset(which_ds=name, input_transform=transform)
    if "amstertime" in name:
        from dataloaders.val.AmsterTimeDataset import AmsterTimeDataset
        return AmsterTimeDataset(split="test", input_transform=transform)
    if "sped" in name:
        from dataloaders.val.SPEDDataset import SPEDDataset
        return SPEDDataset(input_transform=transform)
    if "svox_robotcar" in name:
        subset = name.split("svox_robotcar_", 1)[1]
        from dataloaders.val.RobotCarSVOXDataset import RobotCarSVOXDataset
        return RobotCarSVOXDataset(query_subset=subset, input_transform=transform)
    if "svox" in name:
        from dataloaders.val.SVOXDataset import SVOXDataset
        return SVOXDataset(input_transform=transform)
    if name == "baidu_original":
        from dataloaders.val.baidu_original_dataloader import BaiduOriginalDataset
        return BaiduOriginalDataset(
            input_transform=transform, threshold_m=baidu_original_threshold,
        )
    if "baidu" in name:
        from dataloaders.val.BaiduDataset import BaiduDataset
        return BaiduDataset(input_transform=transform, threshold_m=baidu_threshold)
    if "hawkins" in name:
        from dataloaders.val.HawkinsDataset import HawkinsDataset
        return HawkinsDataset(input_transform=transform)
    if "laurel" in name:
        from dataloaders.val.LaurelCavernsDataset import LaurelCavernsDataset
        return LaurelCavernsDataset(input_transform=transform)
    if "aerialvl" in name:
        from dataloaders.val.AerialVLDataset import AerialVLDataset
        return AerialVLDataset(input_transform=transform)
    raise ValueError(f"Unknown dataset: {name}")
