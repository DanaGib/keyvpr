# ReACE-style GeM trials

## What the code does

Tests whether sampling DINOv2 at SuperPoint keypoints helps one-stage VPR retrieval. Frozen DINOv2 ViT-B/14 features go straight into GeM (fixed p = 3), and the resulting image descriptor is L2-normalized. Nothing is trained. Images are 322x322.

| Trial | Features pooled by GeM | Keypoint caps | Size |
|---|---|---|---|
| T1 | every DINOv2 patch (baseline) | - | 768 |
| T2 | DINOv2 at SuperPoint keypoints | 256, 512, 1536 | 768 |
| T3 | T2 plus SuperPoint descriptors x16 | 1536 | 1024 |
| T4 | DINOv2 at random locations, same count as T2 | 256, 512, 1536 | 768 |

Main comparison: T2 against T4 at the same cap. Smaller caps are the top-scoring part of the larger ones, so an image with fewer than 256 keypoints gives the same descriptor at every cap.

## Files

- `models/reace_gem.py`: settings, the eight runs, and the model
- `eval_reace_gem.py`: evaluation of every run on every dataset
- `tests/test_reace_gem.py`: unit tests

## Run

```bash
cd /home/eng/giborda/delavpr/keyvpr
tmux new -d -s reace_gem "CUDA_VISIBLE_DEVICES=0 env/bin/python -u eval_reace_gem.py 2>&1 | tee logs/reace_gem.log"
```

Reconnect with `tmux attach -t reace_gem`, or read `logs/reace_gem.log`. Use `--trials T1 T2` or `--datasets MSLS Nordland` for a subset.

All recalls go to `results/eval/reace_gem.csv`, one row per run and dataset. The file is updated after each result, and a partial rerun keeps the other rows. If a dataset fails, the script continues and lists the failure at the end. Descriptors are cached in `results/desc_cache_reace_gem/`; delete that folder after a code change that affects features.

## Testing

- Full suite on the CPU: 129 passed, 2 skipped. One duplicate test was later merged and the new test file rerun: 15 passed.
- All 20 datasets load with ground truth.
- The complete script ran on hawkins on the CPU: eight rows in one CSV, and a rerun used the cache.
- Not tested on a GPU.
