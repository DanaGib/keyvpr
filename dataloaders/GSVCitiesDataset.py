"""GSV-Cities place dataset used for SALAD training."""
import pandas as pd
import torch
from PIL import ImageFile
from torch.utils.data import Dataset

from dataloaders.dataset_roots_extra import gsv_cities_root
from dataloaders.gsv_cities_io import default_transform, get_img_name, image_loader
from dataloaders.gsv_cities_table import load_city_dataframes
from dataloaders.paths import require_dir

ImageFile.LOAD_TRUNCATED_IMAGES = True


class GSVCitiesDataset(Dataset):
    """Sample ``img_per_place`` images from each GSV-Cities place.

    Args:
        cities: Training city names.
        img_per_place: Images returned for each place.
        min_img_per_place: Minimum images required to keep a place.
        random_sample_from_each_place: Sample randomly when True.
        transform: Image transform.
        base_path: Optional dataset root. Defaults to ``GSVCITIES_PATH``.
    """

    def __init__(
        self,
        cities=None,
        img_per_place=4,
        min_img_per_place=4,
        random_sample_from_each_place=True,
        transform=default_transform,
        base_path=None,
    ):
        super().__init__()
        root = require_dir(base_path or gsv_cities_root(), "GSVCITIES_PATH")
        self.base_path = str(root) + "/"
        self.cities = cities or ["London", "Boston"]
        if img_per_place > min_img_per_place:
            raise ValueError("img_per_place should be <= min_img_per_place")
        self.img_per_place = img_per_place
        self.min_img_per_place = min_img_per_place
        self.random_sample_from_each_place = random_sample_from_each_place
        self.transform = transform
        self.dataframe = load_city_dataframes(
            self.base_path, self.cities, self.min_img_per_place
        )
        self.places_ids = pd.unique(self.dataframe.index)
        self.total_nb_images = len(self.dataframe)

    def __getitem__(self, index):
        """Return a stacked place tensor and repeated place ids."""
        place = self.dataframe.loc[self.places_ids[index]]
        if self.random_sample_from_each_place:
            place = place.sample(n=self.img_per_place)
        else:
            place = place.sort_values(
                by=["year", "month", "lat"], ascending=False
            )[: self.img_per_place]
        images = []
        for _, row in place.iterrows():
            path = self.base_path + "Images/" + row["city_id"] + "/" + get_img_name(row)
            image = image_loader(path)
            if self.transform is not None:
                image = self.transform(image)
            images.append(image)
        place_id = torch.tensor(self.places_ids[index]).repeat(self.img_per_place)
        return torch.stack(images), place_id

    def __len__(self) -> int:
        """Return the number of places."""
        return len(self.places_ids)
