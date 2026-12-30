#!/usr/bin/env bash
# Run the P1 CLS study sequentially on one GPU. Rerunning resumes.
#
#   bash scripts/cls_gem_eval.sh GPU
#   DRY_RUN=1 bash scripts/cls_gem_eval.sh 0
#
# Results: results/eval/cls_gem.csv. Logs: logs/cls_gem/<run>.log and
# summary.log. The final exit code is also written to logs/cls_gem/exit_code.
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1

[[ $# -eq 1 && $1 =~ ^[0-9]+$ ]] || { echo "Usage: $0 GPU"; exit 2; }
export CUDA_VISIBLE_DEVICES="$1"
# The installed xFormers attention kernel crashes on these GPUs.
export XFORMERS_DISABLED=1
LOGS=logs/cls_gem
PY=(python -u eval_cls_gem.py)

activate_env() {
  # A tmux session may not inherit the caller's active environment.
  if [ ! -f env/bin/activate ] || ! source env/bin/activate; then
    echo "Cannot activate $PWD/env/bin/activate"
    return 1
  fi
  if [ "$(command -v python)" != "$PWD/env/bin/python" ]; then
    echo "python does not resolve to $PWD/env/bin/python"
    return 1
  fi
}

list_runs() {
  python -c 'from models.cls_gem_runs import launch_order
print("\n".join(launch_order()))'
}

# Run one step, keeping its full output in its own log.
step() {
  local name=$1; shift
  local log="$LOGS/$name.log" code
  echo "=== $(date '+%F %T') start $name"
  echo "=== $(date '+%F %T') start $name" >> "$log"
  "${PY[@]}" "$@" >> "$log" 2>&1 9>&-
  code=$?
  echo "=== $(date '+%F %T') end $name (exit $code)"
  [ "$code" -eq 0 ] || tail -n 20 "$log"
  return "$code"
}

queue() {
  local runs name code failed=()
  trap 'echo "Interrupted, stopping the queue."; exit 130' INT TERM HUP
  activate_env || return 1
  runs=$(list_runs) || return 1
  [ -n "$runs" ] || { echo "No runs found"; return 1; }
  if [ -n "${DRY_RUN:-}" ]; then
    echo "${PY[*]} --preflight"
    for name in $runs; do echo "${PY[*]} --runs $name"; done
    return 0
  fi
  step preflight --preflight || { code=$?; echo "Preflight failed"; return "$code"; }
  for name in $runs; do
    step "$name" --runs "$name" || failed+=("$name")
  done
  echo "=== Finished $(date '+%F %T'). Failed: ${failed[*]:-none}"
  [ ${#failed[@]} -eq 0 ]
}

if [ -n "${DRY_RUN:-}" ]; then
  queue
  exit $?
fi

mkdir -p "$LOGS" || exit 1
exec 9> "$LOGS/.lock"
flock -n 9 || { echo "Another cls_gem_eval.sh is already running"; exit 1; }
rm -f "$LOGS/exit_code"
# The pipeline below records the code, so signals must not end this shell first.
trap ':' INT TERM HUP
(queue) 2>&1 | (trap '' INT TERM HUP; exec tee -a "$LOGS/summary.log")
code=${PIPESTATUS[0]}
echo "$code" > "$LOGS/exit_code"
exit "$code"
