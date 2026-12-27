#!/usr/bin/env bash
# Train GeM runs one after another on one GPU.
#
#   bash scripts/gem_train.sh GPU RUN [RUN...]
#   tmux new -d -s train_a "bash scripts/gem_train.sh 0 g1 g2 g3 g4; exec bash"
#
# Run names: g1..g5, plus optional suffixes:
#   _k64    keep at most 64 SuperPoint keypoints
#   _s43    use training seed 43 instead of 42
#   _smoke  600-step collapse check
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
for name in "$@"; do
  if ! [[ $name =~ ^g[1-5](_k[0-9]+)?(_s[0-9]+)?(_smoke)?$ ]]; then
    echo "Unknown run name: $name"; exit 1
  fi
done

mkdir -p logs/gem
failed=()
for name in "$@"; do
  args=(--config "configs/gem/$(config_for "${name%%_*}").yaml" "wandb.run_name=$name")
  [[ $name =~ _k([0-9]+) ]] && args+=("model.superpoint.max_keypoints=${BASH_REMATCH[1]}")
  [[ $name =~ _s([0-9]+) ]] && args+=("training.seed=${BASH_REMATCH[1]}")
  [[ $name == *_smoke ]] && args+=(
    training.max_epochs=1 training.limit_train_batches=600 training.log_interval=100
  )
  echo "=== $name started $(date)"
  env/bin/python main.py "${args[@]}" 2>&1 | tee "logs/gem/train_$name.log" \
    || failed+=("$name")
done
echo "=== Finished $(date). Failed: ${failed[*]:-none}"
[ ${#failed[@]} -eq 0 ]
