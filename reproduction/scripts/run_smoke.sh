#!/usr/bin/env bash
# Run the frozen 2K-step DreamerV3 DMC Proprio smoke.

set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$repo_root"

run_id="${RUN_ID:-20261130-smoke-proprio-walker-walk-s0}"
run_dir="${RUN_DIR:-$repo_root/artifacts/smoke/$run_id}"
osmesa_lib_dir="${DREAMER_OSMESA_LIB_DIR:-$repo_root/.local_deps/osmesa/usr/lib/x86_64-linux-gnu}"

if [[ -e "$run_dir" ]] && [[ -n "$(find "$run_dir" -mindepth 1 -maxdepth 1 -print -quit)" ]]; then
  echo "refusing to reuse non-empty run dir: $run_dir" >&2
  exit 2
fi

if [[ ! -f "$osmesa_lib_dir/libOSMesa.so.8" ]]; then
  echo "missing local OSMesa library: $osmesa_lib_dir/libOSMesa.so.8" >&2
  exit 3
fi

mkdir -p "$run_dir"
export LD_LIBRARY_PATH="$osmesa_lib_dir:${LD_LIBRARY_PATH:-}"
export PYOPENGL_PLATFORM=osmesa
export MPLBACKEND=Agg

set -x
bash ./xvfb_run.sh .venv/bin/python dreamer.py \
  --configs dmc_proprio debug \
  --task dmc_walker_walk \
  --seed 0 \
  --steps 2000 \
  --eval_every 1000 \
  --log_every 1000 \
  --eval_episode_num 1 \
  --envs 1 \
  --device cuda:0 \
  --compile False \
  --video_pred_log False \
  --logdir "$run_dir" 2>&1 | tee "$run_dir/smoke.log"
