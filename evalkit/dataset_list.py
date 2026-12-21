"""Dataset names accepted by the KeyVPR evaluation command."""

DEFAULT_DATASETS = [
    "MSLS",
    "MSLS_Test",
    "MSLS_Challenge_Test",
    "MSLS_blur",
    "MSLS_weather",
    "pitts30k_test",
    "pitts250k_test",
    "Nordland",
    "SPED",
    "amstertime",
    "SVOX",
    "SVOX_robotcar_sun",
    "SVOX_robotcar_snow",
    "SVOX_robotcar_rain",
    "SVOX_robotcar_night",
    "SVOX_robotcar_overcast",
    "baidu",
    "baidu_original",
    "hawkins",
    "laurel_caverns",
    "aerialvl",
]

# Loadable for training checkpoints. Omitted from the default eval sweep.
TRAIN_VAL_DATASETS = ["pitts30k_val"]

KNOWN_DATASETS = DEFAULT_DATASETS + TRAIN_VAL_DATASETS
