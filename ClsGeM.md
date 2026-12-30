# P1: CLS contribution to zero-shot VPR

## What the code does

Measures how much the DINOv2 CLS token contributes to zero-shot VPR, alone and
combined with GeM pooling. Every configuration uses the frozen original Hub
DINOv2 ViT-B/14 in eval mode, 322x322 images, and the unchanged `MaskedGeM`
(p = 3). Nothing is trained and no projection is used.

| Configuration | Descriptor | Caps | Size |
|---|---|---|---|
| T1 | GeM over every patch | - | 768 |
| T2 | GeM over DINOv2 at SuperPoint keypoints | 64, 128, 256, 1536 | 768 |
| T1_cls | T1 GeM output, then raw CLS, then L2 | - | 1536 |
| T2_cls | T2 GeM output, then raw CLS, then L2 | 64, 128, 256, 1536 | 1536 |
| P1.1 | CLS, then L2 | - | 768 |
| P1.2 | CLS appended to the T2 tokens, then GeM, then L2 | 64, 128, 256, 1536 | 768 |

The 15 configurations run on 12 datasets: `MSLS`, `MSLS_Challenge_Test`,
`MSLS_blur`, `MSLS_weather`, `baidu`, `Nordland`, `SVOX`, and the five
`SVOX_robotcar_*` splits. Recalls for T1, T2_k256 and T2_k1536 are reused from
`results/eval/reace_gem.csv` (36 rows). The other 144 rows are computed.

## Reading the results

- **The CLS share in P1.2 depends on the actual valid keypoint count.**
  `MaskedGeM` divides by the number of valid tokens, so the nominal CLS
  contribution is `1 / (n + 1)`, where `n` is the number of valid keypoints in
  that image. The cap only limits `n`: with cap 1536 and 300 valid keypoints
  the share is 1/301. An image with fewer keypoints than the cap gets the same
  share at every larger cap, so read P1.2 against `mean_keypoints`. The actual
  influence also depends on activation magnitudes, because p = 3.
- **Negative CLS values are handled differently.** In P1.2, `MaskedGeM` clamps
  every value below 1e-6, which removes negative CLS values. P1.1, T1_cls and
  T2_cls keep them. A gap between P1.2 and T2_cls therefore reflects both where
  CLS enters and this clamping. With zero keypoints P1.2 returns
  `L2(max(CLS, 1e-6))`, which differs from P1.1.

## Files

- `models/cls_gem_runs.py`, `cls_gem_tokens.py`, `cls_gem.py`: matrix and model
- `evalkit/cls_gem_{csv,reuse,stats,extract,measure,eval,loop}.py`: evaluation
- `evalkit/cls_gem_{parity,preflight}.py`: checks with real weights
- `eval_cls_gem.py` and `scripts/cls_gem_eval.sh`: entry point and launcher
- `tests/test_cls_gem_*.py`, `tests/cls_gem_*helpers.py`: unit tests

## Run

This machine has no `keyvpr` Conda environment. The project uses a virtual
environment, which the launcher also activates itself.

```bash
cd /home/eng/giborda/delavpr/keyvpr
source /home/eng/giborda/delavpr/keyvpr/env/bin/activate
nvidia-smi
DRY_RUN=1 bash scripts/cls_gem_eval.sh 0
tmux new -d -s cls_gem -c /home/eng/giborda/delavpr/keyvpr "bash scripts/cls_gem_eval.sh 0"
```

Replace `0` with a free GPU. Expect about 1 to 1.5 hours and 15 GB of cache.

- Watch with `tmux attach -t cls_gem` (detach with `Ctrl-b d`) or
  `tail -f logs/cls_gem/summary.log`. Each run logs to `logs/cls_gem/<run>.log`.
- `cat logs/cls_gem/exit_code` shows `0` on success and nonzero on failure.
- Rerun the same `tmux new` command to resume. Completed rows are skipped.
- After a code change that affects features, delete
  `results/desc_cache_cls_gem/` and `results/eval/cls_gem.csv`.

## Results columns

`results/eval/cls_gem.csv` is updated after every evaluation.

- `mean_keypoints`: valid keypoints after the cap, excluding CLS, over all
  images. `_db` and `_query` give each split. Blank when SuperPoint is unused.
- `runtime_s`: extraction plus retrieval. Blank for reused rows. `MSLS_blur`,
  `MSLS_weather` and the RobotCar splits reuse a database, so they count only
  query extraction.
- `encode_ms_per_image`: measured once per run on the same MSLS images
  (batch 16), for comparing all rows.
- `source`: `fresh` or `reace_gem`.

## Testing

- `env/bin/python -m pytest tests/test_cls_gem_*.py`: 54 passed.
- Preflight on the CPU with real Hub and SuperPoint weights on two MSLS images:
  CLS equals `x_norm_clstoken`, all eight baselines match `ReaceGeM` or
  `OfficialGeM` on the identical backbone, and T1 and T2 match the cached
  descriptors (cosine 1.0000).
- The full GPU evaluation was not started.
