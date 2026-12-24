# FolderVPRDataset

## What the code does

Evaluation now uses one path table, one folder loader, and one registry.
`FolderVPRDataset` lists database images, then query images, and applies a
dataset-specific ground-truth rule. Training validation uses the same registry.

## Files

- `dataloaders/paths.py`, `dataloaders/dataset_roots.py`, `dataloaders/dataset_roots_extra.py`
- `dataloaders/image_list.py`, `dataloaders/folder_vpr.py`, `dataloaders/gt_rules.py`
- `utils/haversine_gt.py`
- `evalkit/builders.py`, `evalkit/folder_builders.py`, `evalkit/folder_builders_extra.py`
- `dataloaders/val/MapillaryTestDataset.py` and the remaining special GT wrappers
- `dataloaders/GSVCitiesDataloader.py` and the split GSV-Cities helpers
- `tests/test_paths.py`, `tests/test_registry.py`, `tests/test_folder_gt.py`
- `datasets/SPED/SPED_gt.npy`, `datasets/msls_test/*.npy`

## Testing

- `pytest tests/test_datasets.py tests/test_paths.py tests/test_registry.py tests/test_folder_gt.py`: 15 passed
- Every `KNOWN_DATASETS` entry loaded and printed reference/query counts
- S0 pitts30k recalls stayed `94.81 / 91.08` R@1, matching `results/eval/s0_local.csv`
