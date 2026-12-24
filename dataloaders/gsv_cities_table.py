"""Load and filter GSV-Cities metadata tables."""
from typing import Sequence

import pandas as pd


def load_city_dataframes(
    base_path: str, cities: Sequence[str], min_img_per_place: int,
) -> pd.DataFrame:
    """Return concatenated city metadata indexed by unique place id.

    Args:
        base_path: GSV-Cities root that contains ``Dataframes/``.
        cities: City names to load, in order.
        min_img_per_place: Drop places with fewer images than this.

    Returns:
        Dataframe indexed by globally unique place ids.
    """
    frames = []
    for index, city in enumerate(cities):
        frame = pd.read_csv(f"{base_path}Dataframes/{city}.csv")
        frame = frame.sample(frac=1)
        frame["place_id"] = frame["place_id"] + (index * 10**5)
        frames.append(frame)
    table = pd.concat(frames, ignore_index=True)
    kept = table[
        table.groupby("place_id")["place_id"].transform("size") >= min_img_per_place
    ]
    return kept.set_index("place_id")
