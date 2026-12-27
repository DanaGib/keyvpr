# KeyVPR

Train SALAD, and evaluate SALAD, SeLaVPR, CricaVPR, and MixVPR on the same databases.

## Setup

```bash
conda env create -f environment.yml
conda activate keyvpr
bash baselines/download_assets.sh
```

The download script puts pretrained weights in `weights/` and the SelaVPR source in `third_party/`. Both directories are gitignored. CricaVPR downloads through torch.hub on first use.

## Train SALAD

Training uses GSV-Cities. Checkpoints are chosen on `pitts30k_val`, which is not part of the default evaluation sweep.

```bash
python main.py
python main.py wandb.run_name=baseline_v1
python main.py --config configs/s4_superpoint_salad.yaml wandb.run_name=s4_local
```

S1-S4 freeze the S0 backbone and copy its SALAD head. S4 samples DINOv2 at SuperPoint keypoints, concatenates L2-normalized local descriptors, and trains a projection plus the copied head. SuperPoint weights download to `weights/superpoint_v1.pth` on first use. Evaluate each run with a dedicated `--cache_dir`.

The GSV-Cities root defaults to `$DATASETS_ROOT/gsv_cities`. Override it with `GSVCITIES_PATH`.

## Evaluate

`eval_all.py` runs inference, then recall, on every default database unless `--datasets` is set. `--models` takes one name or several: `salad`, `selavpr`, `cricavpr`, `mixvpr_512`, `mixvpr_4096`. SALAD requires `--ckpt`. Descriptors are cached under `results/desc_cache/<model_id>/<dataset>/` and reused when the array lengths still match.

```bash
python eval_all.py --models salad --ckpt weights/dino_salad.ckpt
python eval_all.py --models selavpr cricavpr mixvpr_4096
python eval_all.py --models salad selavpr --ckpt path/to/last.ckpt
python eval_all.py --models cricavpr --datasets SPED Nordland
python eval_all.py --models selavpr --profile
python eval_all.py --models salad --ckpt weights/dino_salad.ckpt \
    --database_folder /path/to/database --queries_folder /path/to/queries
```

The recall CSV is `results/eval/<timestamp>.csv` with columns `model`, `dataset`, `R@1`, `R@5`, `R@10`, `R@20`. SeLaVPR recalls are after re-ranking. `--profile` writes a second CSV under `results/profile/` with encode time, retrieval time, and descriptor size. SALAD is evaluated at 322x322. The other models use their authors' image sizes.

Default databases: MSLS, MSLS_Test, MSLS_Challenge_Test, MSLS_blur, MSLS_weather, pitts30k_test, pitts250k_test, Nordland, SPED, amstertime, SVOX, the five RobotCar weather splits, baidu, baidu_original, hawkins, laurel_caverns, aerialvl. `pitts30k_val` can be requested with `--datasets` and is the training monitor.

MSLS_Test has no public ground truth here. That row leaves recalls empty and writes prediction indices to `results/predictions/`. Two-folder eval uses UTM 25 m positives unless `--positive_dist_threshold` or `--no_labels` is set.

## Dataset paths

Set `DATASETS_ROOT` when the shared image tree is not `/home/shared/datasets`. Named datasets first look for the Berton layout:

```text
$DATASETS_ROOT/<name>/images/<split>/database
$DATASETS_ROOT/<name>/images/<split>/queries
```

If that tree is missing, the loader falls back to the older layout already used on this machine, such as `msls/val`, `nordland/test`, `SPEDTEST/ref`, and `svox/images/test/gallery`. Named SPED keeps the 607/607 `ref`/`query` split and `datasets/SPED/SPED_gt.npy`.

Leftover index files live under `VPR_INDEX_PATH`, which defaults to `<repo>/datasets`. This repo keeps `SPED/SPED_gt.npy` and the official `msls_test` image lists there.

Override these environment variables when a dataset lives somewhere else: `DATASETS_ROOT`, `VPR_INDEX_PATH`, `GSVCITIES_PATH`, `MSLS_VAL_PATH`, `MSLS_PATH`, `MSLS_CHALLENGE_GT_PATH`, `NORDLAND_PATH`, `SPED_PATH`, `PITTS_PATH`, `PITTS250K_PATH`, `AMSTERTIME_PATH`, `SVOX_PATH`, `BAIDU_PATH`, `BAIDU_THRESHOLD_M`, `BAIDU_ORIGINAL_PATH`, `BAIDU_ORIGINAL_THRESHOLD_M`, `HAWKINS_PATH`, `LAUREL_PATH`, `AERIALVL_PATH`, `AERIALVL_LEVEL`.
