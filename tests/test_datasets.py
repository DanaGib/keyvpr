"""Default evaluation databases."""
from evalkit.dataset_list import DEFAULT_DATASETS, KNOWN_DATASETS

EXPECTED = [
    "MSLS", "MSLS_Test", "MSLS_Challenge_Test", "MSLS_blur", "MSLS_weather",
    "pitts30k_test", "pitts250k_test", "Nordland", "SPED", "amstertime",
    "SVOX", "SVOX_robotcar_sun", "SVOX_robotcar_snow", "SVOX_robotcar_rain",
    "SVOX_robotcar_night", "SVOX_robotcar_overcast", "baidu", "baidu_original",
    "hawkins", "laurel_caverns", "aerialvl",
]
DROPPED = {
    "SFXL_v1", "SFXL_v2", "SFXL_night", "SFXL_occlusion", "meshvpr", "pitts30k_val",
}


def test_default_databases_match_the_agreed_list():
    """The sweep covers every kept database and nothing that was dropped."""
    assert DEFAULT_DATASETS == EXPECTED
    assert DROPPED.isdisjoint(DEFAULT_DATASETS)


def test_training_split_is_loadable_but_not_default():
    """pitts30k_val stays available for checkpoint selection."""
    assert "pitts30k_val" in KNOWN_DATASETS
    assert "pitts30k_val" not in DEFAULT_DATASETS
