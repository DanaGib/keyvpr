#!/usr/bin/env bash
# Train GeM runs one after another on one GPU.
#
#   bash scripts/gem_train.sh GPU RUN [RUN...]
#   tmux new -d -s smoke "bash scripts/gem_train.sh 0 g1_native16_smoke; exec bash"
#
# Run names: g<1-5>_<recipe>[_k<cap>][_s<seed>][_smoke], for example
#   g2_native16_k64   G2, primary recipe, at most 64 keypoints
#   g3_native16_s43   G3, primary recipe, seed 43 instead of 42
#   g1_native16_lr3e4 G1 at learning rate 3e-4, used only if the LR rule triggers
#   g1_native16_smoke 600-step collapse check
# Recipes: native16 (primary), unit, native1, ft4unit (historical).
# LR=<value> changes the learning rate, only for the plan's learning-rate rule.
# Extra learning-rate runs must use a new name that includes _lr..., so the
# 6e-5 logs are never overwritten.
# A run whose log already exists is refused, so results are never overwritten.
# DRY_RUN=1 prints the training commands without running them.
# Console logs go to logs/gem/train_<run>.log.
set -uo pipefail
trap 'echo "Interrupted, stopping the queue."; exit 130' INT
cd "$(dirname "$0")/.." || exit 1

config_for() {
  case "$1" in
    g1) echo g1_dense ;;
    g2) echo g2_sampled ;;
    g3) echo g3_concat ;;
    g4) echo g4_superpoint_only ;;
    g5) echo g5_uniform ;;
    *) return 1 ;;
  esac
}

[ $# -ge 2 ] || { echo "Usage: $0 GPU RUN [RUN...]"; exit 1; }
[[ $1 =~ ^[0-9]+$ ]] || { echo "GPU must be a number, got '$1'"; exit 1; }
export CUDA_VISIBLE_DEVICES="$1"; shift
# The installed xFormers attention kernel crashes on these GPUs.
export XFORMERS_DISABLED=1

# Reject bad names now, not hours into the queue.
pattern='^g[1-5]_(native16|unit|native1|ft4unit)(_k[0-9]+)?(_s[0-9]+)?(_lr[0-9a-z]+)?(_smoke)?$'
for name in "$@"; do
  [[ $name =~ $pattern ]] || { echo "Unknown run name: $name"; exit 1; }
  [[ $name == g1_* && $name =~ _k[0-9] ]] && { echo "G1 has no keypoint cap: $name"; exit 1; }
  [ -e "logs/gem/train_$name.log" ] && { echo "logs/gem/train_$name.log exists; pick a new name"; exit 1; }
done

mkdir -p logs/gem
failed=()
for name in "$@"; do
  [[ $name =~ ^g[1-5]_([a-z0-9]+) ]] && recipe=${BASH_REMATCH[1]}
  args=(--config "configs/gem/$(config_for "${name%%_*}").yaml" "wandb.run_name=$name")
  case "$recipe" in
    unit) args+=(model.fusion.dino_l2=true model.fusion.sp_scale=1.0) ;;
    native1) args+=(model.fusion.sp_scale=1.0) ;;
    ft4unit) args+=(model.fusion.dino_l2=true model.fusion.sp_scale=1.0
      model.freeze_backbone=false model.backbone.num_trainable_blocks=4) ;;
  esac
  [[ $name =~ _k([0-9]+) ]] && args+=("model.superpoint.max_keypoints=${BASH_REMATCH[1]}")
  [[ $name =~ _s([0-9]+) ]] && args+=("training.seed=${BASH_REMATCH[1]}")
  [[ $name == *_smoke ]] && args+=(
    training.max_epochs=1 training.limit_train_batches=600 training.log_interval=100
  )
  [ -n "${LR:-}" ] && args+=("training.lr=$LR")
  if [ -n "${DRY_RUN:-}" ]; then echo "env/bin/python main.py ${args[*]}"; continue; fi
  echo "=== $name started $(date)"
  env/bin/python main.py "${args[@]}" 2>&1 | tee "logs/gem/train_$name.log" \
    || failed+=("$name")
done
echo "=== Finished $(date). Failed: ${failed[*]:-none}"
[ ${#failed[@]} -eq 0 ]
