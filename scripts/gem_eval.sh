#!/usr/bin/env bash
# Evaluate the newest completed training run of each name at 322x322.
#
#   bash scripts/gem_eval.sh GPU RUN [RUN...]
#   tmux new -d -s eval "bash scripts/gem_eval.sh 0 g1 g2 g3 g4 g5; exec bash"
#
# Use the same names as gem_train.sh. Recalls go to results/eval/<run>.csv and
# console logs to logs/gem/eval_<run>.log.
set -uo pipefail
trap 'echo "Interrupted, stopping the queue."; exit 130' INT
cd "$(dirname "$0")/.." || exit 1

[ $# -ge 2 ] || { echo "Usage: $0 GPU RUN [RUN...]"; exit 1; }
[[ $1 =~ ^[0-9]+$ ]] || { echo "GPU must be a number, got '$1'"; exit 1; }
export CUDA_VISIBLE_DEVICES="$1"; shift
# The installed xFormers attention kernel crashes on these GPUs.
export XFORMERS_DISABLED=1

mkdir -p logs/gem results/eval
failed=()
runs=()
for name in "$@"; do
  # An epoch03 checkpoint exists only when all 4 epochs finished.
  finished=$(ls -d logs/checkpoints/"${name}"_[0-9]*/*epoch03*.ckpt 2>/dev/null \
    | sort | tail -1)
  if [ -z "$finished" ]; then
    echo "No completed training run for $name"
    failed+=("$name")
    continue
  fi
  run_dir=$(dirname "$finished")
  echo "=== $name: $run_dir"
  if env/bin/python eval_all.py --models salad --ckpt "$run_dir/last.ckpt" \
    --datasets pitts30k_val pitts30k_test MSLS \
    --cache_dir results/desc_cache_gem --csv "results/eval/$name.csv" \
    2>&1 | tee "logs/gem/eval_$name.log"
  then
    runs+=("${name^^}=$(basename "$run_dir")")
  else
    failed+=("$name")
  fi
done
echo "=== Finished $(date). Failed: ${failed[*]:-none}"
echo "Paired report:"
echo "env/bin/python -m evalkit.gem_report --dataset pitts30k_test --runs ${runs[*]:-none}"
[ ${#failed[@]} -eq 0 ]
