# Frozen official SALAD trials

## What the code does

Tests SuperPoint sampling on the frozen official SALAD DINOv2 backbone. Nothing is trained. Images are 322x322. Group 1 and Group 3 use only the DINOv2 weights from `weights/dino_salad.ckpt`. Group 2 also uses the frozen official SALAD head.

| Run | Features | Size |
|---|---|---|
| T1 | GeM over every patch | 768 |
| T2_k256, T2_k1536 | GeM over DINOv2 at SuperPoint keypoints | 768 |
| T3_k256, T3_k1536 | T2 rows plus SuperPoint descriptors x16 | 1024 |
| T1_cls, T2_*_cls, T3_*_cls | Same GeM vector, then raw CLS, then L2 | 1536 or 1792 |
| salad_T1 | Dense official SALAD | 8448 |
| salad_T2_k256, salad_T2_k1536 | Sampled rows through sparse SALAD | 8448 |

T3 keeps native DINOv2 rows. SuperPoint descriptors are already unit length and are multiplied by 16. CLS-on concatenates CLS after GeM. salad_T2 fills short images to 65 tokens and writes the fill rate.

## Files

- `models/official_salad.py`: load the frozen official backbone and head
- `models/frozen_official_*.py`, `models/salad_fill.py`: runs and models
- `eval_frozen_official.py`: evaluation
- `tests/test_frozen_official_*.py`: unit tests

## Run

```bash
cd /home/eng/giborda/delavpr/keyvpr
tmux new -d -s frozen_official "CUDA_VISIBLE_DEVICES=0 env/bin/python -u eval_frozen_official.py 2>&1 | tee logs/frozen_official.log"
```

Reconnect with `tmux attach -t frozen_official`, or read `logs/frozen_official.log`. Use `--runs T1 salad_T1` or `--datasets MSLS Nordland` for a subset.

Results go to `results/eval/frozen_official.csv`. Completed rows are skipped on rerun. Datasets exclude `MSLS_Test` and `pitts250k_test`. Caches are in `results/desc_cache_frozen_official/<run>/<dataset>/`.

## Testing

- Full CPU suite: 148 passed, 2 skipped.
- New tests: 19 passed.
- CPU smoke encode with official weights: T1, T1_cls, T2_k256, T3_k256, T3_k256_cls, salad_T1, salad_T2_k256.
- Full GPU evaluation was not started.
