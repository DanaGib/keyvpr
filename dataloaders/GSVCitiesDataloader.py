"""Lightning data module for GSV-Cities training and VPR validation."""
import pytorch_lightning as pl
from torch.utils.data.dataloader import DataLoader
from torchvision import transforms as T

from dataloaders.GSVCitiesDataset import GSVCitiesDataset
from dataloaders.gsv_cities_cities import IMAGENET_MEAN_STD, TRAIN_CITIES
from dataloaders.gsv_cities_stats import print_stats
from dataloaders.gsv_cities_val import load_val_datasets


class GSVCitiesDataModule(pl.LightningDataModule):
    """Train on GSV-Cities and validate with the shared evaluation registry."""

    def __init__(
        self,
        batch_size=32,
        img_per_place=4,
        min_img_per_place=4,
        shuffle_all=False,
        image_size=(480, 640),
        num_workers=4,
        show_data_stats=True,
        cities=TRAIN_CITIES,
        mean_std=IMAGENET_MEAN_STD,
        batch_sampler=None,
        random_sample_from_each_place=True,
        val_set_names=None,
    ):
        super().__init__()
        self.batch_size = batch_size
        self.img_per_place = img_per_place
        self.min_img_per_place = min_img_per_place
        self.shuffle_all = shuffle_all
        self.image_size = image_size
        self.num_workers = num_workers
        self.batch_sampler = batch_sampler
        self.show_data_stats = show_data_stats
        self.cities = cities
        self.mean_dataset = mean_std["mean"]
        self.std_dataset = mean_std["std"]
        self.random_sample_from_each_place = random_sample_from_each_place
        self.val_set_names = val_set_names or ["pitts30k_val", "msls_val"]
        self.save_hyperparameters()
        self.train_transform = T.Compose([
            T.Resize(image_size, interpolation=T.InterpolationMode.BILINEAR),
            T.RandAugment(num_ops=3, interpolation=T.InterpolationMode.BILINEAR),
            T.ToTensor(),
            T.Normalize(mean=self.mean_dataset, std=self.std_dataset),
        ])
        self.valid_transform = T.Compose([
            T.Resize(image_size, interpolation=T.InterpolationMode.BILINEAR),
            T.ToTensor(),
            T.Normalize(mean=self.mean_dataset, std=self.std_dataset),
        ])
        self.train_loader_config = {
            "batch_size": self.batch_size, "num_workers": self.num_workers,
            "drop_last": False, "pin_memory": True, "shuffle": self.shuffle_all,
        }
        self.valid_loader_config = {
            "batch_size": self.batch_size, "num_workers": self.num_workers // 2,
            "drop_last": False, "pin_memory": True, "shuffle": False,
        }

    def setup(self, stage):
        """Load training data and registry validation sets."""
        if stage == "fit":
            self.reload()
            self.val_datasets = load_val_datasets(
                self.val_set_names, self.valid_transform
            )
            if self.show_data_stats:
                print_stats(
                    self.train_dataset, self.val_set_names, self.batch_size,
                    self.img_per_place, self.image_size,
                )

    def reload(self):
        """Reload the training dataset, matching the original epoch routine."""
        self.train_dataset = GSVCitiesDataset(
            cities=self.cities,
            img_per_place=self.img_per_place,
            min_img_per_place=self.min_img_per_place,
            random_sample_from_each_place=self.random_sample_from_each_place,
            transform=self.train_transform,
        )

    def train_dataloader(self):
        """Return the training loader after reloading places."""
        self.reload()
        return DataLoader(dataset=self.train_dataset, **self.train_loader_config)

    def val_dataloader(self):
        """Return one loader per validation dataset."""
        return [
            DataLoader(dataset=val_dataset, **self.valid_loader_config)
            for val_dataset in self.val_datasets
        ]
