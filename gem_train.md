# Primary GeM series: build summary

The revised native16 series is implemented. Training and evaluation were not started.

## What the code does

Primary runs freeze DINOv2, keep native DINOv2 rows, scale SuperPoint rows by 16 once, and train only the linear layer and GeM exponent. Run names, caches and CSVs are separate from the historical series.

## Files

Recipe and tokens: `models/gem_recipe.py`, `models/gem_tokens.py`, `models/gem_points.py`, `models/gem_stats.py`, `vpr_gem_model.py`, `models/aggregators/gem.py`.
Configs: `configs/gem/*.yaml`.
Eval: `evalkit/gem_ckpt.py`, `evalkit/paired_stats.py`, `evalkit/gem_report.py`.
Scripts: `scripts/gem_train.sh`, `scripts/gem_eval.sh`, `scripts/gem_smoke_check.py`, `scripts/gem_lr_rule.py`.

## Tests

`CUDA_VISIBLE_DEVICES="" XFORMERS_DISABLED=1 env/bin/python -m pytest -q tests` gave 114 passed and 2 skipped.
C3: historical G2 re-encoded 64 pitts30k_val images within 16-bit tolerance of its cache.
