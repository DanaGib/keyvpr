"""Pretty-print GSV-Cities training and validation statistics."""
from prettytable import PrettyTable

from dataloaders.gsv_cities_cities import TRAIN_CITIES


def print_stats(train_dataset, val_set_names, batch_size, img_per_place, image_size):
    """Print city, place, and batch statistics for one training run.

    Args:
        train_dataset: Loaded GSV-Cities dataset.
        val_set_names: Validation split names.
        batch_size: Places per training batch.
        img_per_place: Images sampled from each place.
        image_size: Training resize ``(H, W)``.
    """
    print()
    table = PrettyTable()
    table.field_names = ["Data", "Value"]
    table.align["Data"] = "l"
    table.align["Value"] = "l"
    table.header = False
    table.add_row(["# of cities", f"{len(TRAIN_CITIES)}"])
    table.add_row(["# of places", f"{train_dataset.__len__()}"])
    table.add_row(["# of images", f"{train_dataset.total_nb_images}"])
    print(table.get_string(title="Training Dataset"))
    print()

    table = PrettyTable()
    table.field_names = ["Data", "Value"]
    table.align["Data"] = "l"
    table.align["Value"] = "l"
    table.header = False
    for i, val_set_name in enumerate(val_set_names):
        table.add_row([f"Validation set {i+1}", f"{val_set_name}"])
    print(table.get_string(title="Validation Datasets"))
    print()

    table = PrettyTable()
    table.field_names = ["Data", "Value"]
    table.align["Data"] = "l"
    table.align["Value"] = "l"
    table.header = False
    table.add_row(["Batch size (PxK)", f"{batch_size}x{img_per_place}"])
    table.add_row(
        ["# of iterations", f"{train_dataset.__len__() // batch_size}"]
    )
    table.add_row(["Image size", f"{image_size}"])
    print(table.get_string(title="Training config"))
    print()
