d# check_datasets

## What the code does

`check_datasets.py` loads every named evaluation dataset, opens the first
database and query image, checks ground-truth length, and confirms the
two-folder pitts30k test pair has the same counts as named `pitts30k_test`.
It then loads pretrained SALAD from `weights/dino_salad.ckpt` and encodes
8 database plus 8 query images from SPED, Nordland, MSLS, pitts30k_test,
and amstertime.

## Files

- `check_datasets.py`
- `check_load.py`
- `tests/test_check_datasets.py`

## Testing

- `pytest tests/test_check_datasets.py`: 5 passed
- `XFORMERS_DISABLED=1 ./env/bin/python check_datasets.py`: every named
  dataset loaded, folder pitts30k test matched 10000/6816, and each fragile
  split encoded `(16, 8448)` descriptors. The script printed `OK`.
