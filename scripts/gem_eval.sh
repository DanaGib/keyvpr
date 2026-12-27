#!/usr/bin/env bash
# Evaluate the newest completed training run of each name at 322x322.
#
#   bash scripts/gem_eval.sh GPU RUN [RUN...]
#   DATASETS="pitts30k_val" bash scripts/gem_eval.sh 0 g1_native16 g2_native16
#
# DATASETS defaults to "pitts30k_val". Evaluate pitts30k_test and MSLS only
# after every decision is fixed. DRY_RUN=1 prints the commands without running.
# Recalls go to results/eval/<run>__<datasets>.csv,
# descriptors to results/desc_cache_gem_v2, logs to logs/gem/eval_<run>__<datasets>.log.
set -uo pipefail
trap 'echo "Interrupted, stopping the queue."; exit 130' INT
cd "$(dirname "$0")/.." || exit 1

[ $# -ge 2 ] || { echo "Usage: $0 GPU RUN [RUN...]"; exit 1; }
[[ $1 =~ ^[0-9]+$ ]] || { echo "GPU must be a number, got '$1'"; exit 1; }
export CUDA_VISIBLE_DEVICES="$1"; shift
# The installed xFormers attention kernel crashes on these GPUs.
export XFORMERS_DISABLED=1
DATASETS=${DATASETS:-pitts30k_val}
tag=${DATASETS// /_}
cache=results/desc_cache_gem_v2
pattern='^g[1-5]_(native16|unit|native1|ft4unit)(_k[0-9]+)?(_s[0-9]+)?(_lr[0-9a-z]+)?$'
for name in "$@"; do
  [[ $name =~ $pattern ]] || { echo "Unknown run name: $name"; exit 1; }
done
[[ " $* " == *"ft4unit"* ]] && cache=results/desc_cache_gem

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
  if [ -n "${DRY_RUN:-}" ]; then
    echo "eval_all.py --ckpt $run_dir/last.ckpt --datasets $DATASETS --cache_dir $cache"
    runs+=("${name^^}=$(basename "$run_dir")"); continue
  fi
  # shellcheck disable=SC2086
  if env/bin/python eval_all.py --models salad --ckpt "$run_dir/last.ckpt" \
    --datasets $DATASETS --cache_dir "$cache" \
    --csv "results/eval/${name}__${tag}.csv" \
    2>&1 | tee "logs/gem/eval_${name}__${tag}.log"
  then
    runs+=("${name^^}=$(basename "$run_dir")")
  else
    failed+=("$name")
  fi
done
echo "=== Finished $(date). Failed: ${failed[*]:-none}"
echo "Paired report:"
echo "env/bin/python -m evalkit.gem_report --dataset <dataset> --cache_dir $cache --runs ${runs[*]:-none}"
[ ${#failed[@]} -eq 0 ]
