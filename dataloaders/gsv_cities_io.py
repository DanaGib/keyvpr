"""Image naming and loading helpers for GSV-Cities."""
from PIL import Image, UnidentifiedImageError
from torchvision import transforms as T

default_transform = T.Compose([
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def image_loader(path: str) -> Image.Image:
    """Load one RGB image, or a blank fallback if the file is unreadable.

    Args:
        path: Absolute image path.

    Returns:
        A PIL RGB image.
    """
    try:
        return Image.open(path).convert("RGB")
    except UnidentifiedImageError:
        print(f"Image {path} could not be loaded")
        return Image.new("RGB", (224, 224))


def get_img_name(row) -> str:
    """Return the GSV-Cities filename encoded by one dataframe row.

    Args:
        row: Pandas row whose index is the place id.

    Returns:
        JPEG filename stored under ``Images/<city_id>/``.
    """
    city = row["city_id"]
    place_id = str(row.name % 10**5).zfill(7)
    year = str(row["year"]).zfill(4)
    month = str(row["month"]).zfill(2)
    northdeg = str(row["northdeg"]).zfill(3)
    lat, lon = str(row["lat"]), str(row["lon"])
    panoid = row["panoid"]
    return (
        f"{city}_{place_id}_{year}_{month}_{northdeg}_{lat}_{lon}_{panoid}.jpg"
    )
