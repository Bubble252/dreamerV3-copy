#!/usr/bin/env bash
# Run frozen DMC screen cells on one or two exclusively assigned GPUs.

set -uo pipefail

repo_root="${SCREEN_REPO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
worktree="${SCREEN_WORKTREE:?set SCREEN_WORKTREE to the clean remote checkout}"
run_root="${SCREEN_RUN_ROOT:?set SCREEN_RUN_ROOT}"
checkpoint_root="${SCREEN_CHECKPOINT_ROOT:?set SCREEN_CHECKPOINT_ROOT}"
r2_root="${R2DREAMER_ROOT:?set R2DREAMER_ROOT}"
main_python="${MAIN_PYTHON:?set MAIN_PYTHON}"
r2_python="${R2_PYTHON:?set R2_PYTHON}"
gpu_a="${SCREEN_GPU:?set SCREEN_GPU to the first audited free GPU}"
gpu_b="${SCREEN_SECONDARY_GPU:-}"
gpu="$gpu_a"
profile="${SCREEN_PROFILE:-full}"
monitor_timeout_seconds="${SCREEN_MONITOR_TIMEOUT_SECONDS:-345600}"
capture_script="$repo_root/reproduction/scripts/capture_milestone_checkpoints.py"
analysis_script="$repo_root/reproduction/scripts/analyze_completed_run.py"

mkdir -p "$run_root" "$checkpoint_root"
exec > >(tee -a "$run_root/queue.log") 2>&1

log() {
  printf '%s %s\n' "$(date -Is)" "$*"
}

wait_for_gpu() {
  while true; do
    local pids jobs="" pid command cwd visible
    pids="$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader)"
    while read -r pid command; do
      [[ "$command" == *dreamer.py* || "$command" == *train.py* ]] || continue
      visible="$(tr '\0' '\n' < "/proc/$pid/environ" 2>/dev/null |
        sed -n 's/^CUDA_VISIBLE_DEVICES=//p')"
      [[ "$visible" == "$gpu" ]] || continue
      cwd="$(readlink -f "/proc/$pid/cwd" 2>/dev/null || true)"
      if [[ "$cwd" == "$worktree" || "$cwd" == "$r2_root" ]]; then
        jobs+="$pid "
      fi
    done < <(ps -eo pid=,cmd=)
    if [[ -z "${pids//[[:space:]]/}" ]] && [[ -z "${jobs//[[:space:]]/}" ]]; then
      sleep 30
      return 0
    fi
    log "GPU $gpu still has screen work; compute processes: ${pids:-none}"
    sleep 60
  done
}

prepare_cell() {
  local cell="$1"
  local run_dir="$run_root/$cell"
  local checkpoint_dir="$checkpoint_root/$cell"
  if [[ -e "$run_dir" ]] && [[ -n "$(find "$run_dir" -mindepth 1 -maxdepth 1 -print -quit)" ]]; then
    log "$cell run directory already exists; preserving it"
    return 1
  fi
  mkdir -p "$run_dir" "$checkpoint_dir"
  printf '%s\n' "$run_dir"
}

analyze_cell() {
  local cell="$1"
  local implementation="$2"
  local domain="$3"
  local task="$4"
  local run_dir checkpoint_dir
  run_dir="$run_root/$cell"
  checkpoint_dir="$checkpoint_root/$cell"
  log "analyzing $cell before continuing"
  "$main_python" "$analysis_script" \
    --run-dir "$run_dir" \
    --checkpoint-dir "$checkpoint_dir" \
    --cell-id "$cell" \
    --implementation "$implementation" \
    --domain "$domain" \
    --task "$task" \
    --seed 0 \
    --episodes 10 \
    --gpu "$gpu" \
    --main-python "$main_python" \
    --r2-python "$r2_python" \
    --r2-root "$r2_root"
}

analyze_existing_main_cell() {
  local cell="$1"
  local domain="$2"
  local task="$3"
  local run_dir="$run_root/$cell"
  if [[ ! -e "$run_dir" ]] || [[ -z "$(find "$run_dir" -mindepth 1 -maxdepth 1 -print -quit)" ]]; then
    return 0
  fi
  wait_for_gpu
  analyze_cell "$cell" dreamerv3-torch "$domain" "$task"
}

wait_for_active_pids() {
  local pids="${*:-${SCREEN_ACTIVE_PIDS:-}}"
  local pid
  for pid in $pids; do
    while kill -0 "$pid" 2>/dev/null; do
      log "active run PID $pid is still alive"
      sleep 60
    done
  done
}

run_main_cell() {
  local cell="$1"
  local domain="$2"
  local task="$3"
  local steps="$4"
  local policy="$5"
  local run_dir checkpoint_dir monitor_pid=0 train_pid
  run_dir="$(prepare_cell "$cell")" || return 0
  checkpoint_dir="$checkpoint_root/$cell"
  wait_for_gpu
  log "starting $cell on GPU $gpu"
  (
    cd "$worktree"
    CUDA_VISIBLE_DEVICES="$gpu" MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa \
      "$main_python" dreamer.py \
      --configs "$domain" \
      --task "$task" \
      --seed 0 \
      --steps "$steps" \
      --eval_episode_num 10 \
      --envs 16 \
      --device cuda:0 \
      --logdir "$run_dir"
  ) > "$run_dir/console.log" 2>&1 &
  train_pid=$!
  if [[ "$policy" == "milestones" ]]; then
    "$main_python" "$capture_script" \
      --run-dir "$run_dir" \
      --domain "$domain" \
      --output-root "$checkpoint_dir" \
      --timeout-seconds "$monitor_timeout_seconds" \
      --tolerance-steps 512 \
      --interval-steps 100000 \
      --watch-pid "$train_pid" \
      > "$run_dir/checkpoint_monitor.log" 2>&1 &
    monitor_pid=$!
  fi
  wait "$train_pid"
  local status=$?
  if [[ "$monitor_pid" -gt 0 ]]; then
    wait "$monitor_pid"
  fi
  if [[ "$status" -eq 0 ]] && [[ "$policy" == "final" ]]; then
    cp "$run_dir/latest.pt" "$checkpoint_dir/final.pt"
    sha256sum "$checkpoint_dir/final.pt"
  fi
  if [[ "$status" -eq 0 ]]; then
    analyze_cell "$cell" dreamerv3-torch "$domain" "$task" || status=$?
  fi
  log "$cell exited with status $status"
  return "$status"
}

run_r2_cell() {
  local cell="$1"
  local domain="$2"
  local task="$3"
  local steps="$4"
  local policy="$5"
  local run_dir checkpoint_dir checkpoint_targets monitor_pid=0 train_pid
  run_dir="$(prepare_cell "$cell")" || return 0
  checkpoint_dir="$checkpoint_root/$cell"
  if [[ "$domain" == "dmc_proprio" ]]; then
    checkpoint_targets="100000,125000,200000,250000,300000,400000,500000"
  else
    checkpoint_targets="100000,200000,250000,300000,400000,500000,600000,700000,800000,900000,1000000"
  fi
  wait_for_gpu
  log "starting $cell on GPU $gpu"
  (
    cd "$r2_root"
    CUDA_VISIBLE_DEVICES="$gpu" MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa TORCHDYNAMO_DISABLE=1 \
      DREAMERV3_HARNESS_SCRIPTS="$repo_root/reproduction/scripts" \
      R2_CHECKPOINT_DIR="$checkpoint_dir" \
      R2_CHECKPOINT_TARGETS="$checkpoint_targets" \
      R2_RUN_DIR="$run_dir" \
      "$r2_python" train.py \
      env="$domain" \
      env.task="$task" \
      seed=0 \
      device=cuda:0 \
      model.rep_loss=dreamer \
      env.env_num=16 \
      trainer.eval_episode_num=10 \
      trainer.steps="$steps" \
      logdir="$run_dir"
  ) > "$run_dir/console.log" 2>&1 &
  train_pid=$!
  if [[ "$policy" == "milestones" && "${R2_INTEGRATED_CHECKPOINTS:-1}" != "1" ]]; then
    "$main_python" "$capture_script" \
      --run-dir "$run_dir" \
      --domain "$domain" \
      --output-root "$checkpoint_dir" \
      --timeout-seconds "$monitor_timeout_seconds" \
      --tolerance-steps 128 \
      --interval-steps 100000 \
      --watch-pid "$train_pid" \
      > "$run_dir/checkpoint_monitor.log" 2>&1 &
    monitor_pid=$!
  fi
  wait "$train_pid"
  local status=$?
  if [[ "$monitor_pid" -gt 0 ]]; then
    wait "$monitor_pid"
  fi
  if [[ "$status" -eq 0 ]] && [[ "$policy" == "final" ]]; then
    cp "$run_dir/latest.pt" "$checkpoint_dir/final.pt"
    sha256sum "$checkpoint_dir/final.pt"
  fi
  if [[ "$status" -eq 0 ]]; then
    analyze_cell "$cell" r2dreamer "$domain" "$task" || status=$?
  fi
  log "$cell exited with status $status"
  return "$status"
}

case "$profile" in
  reduced)
    if [[ -z "$gpu_b" ]]; then
      analyze_existing_main_cell main-proprio-walker-walk-s0 dmc_proprio dmc_walker_walk || {
        log "stopping reduced queue after invalid main-proprio analysis"
        exit 1
      }
      run_main_cell main-vision-walker-walk-s0 dmc_vision dmc_walker_walk 1000000 milestones || {
        log "stopping reduced queue after main-vision failure"
        exit 1
      }
      run_r2_cell r2-proprio-walker-walk-s0 dmc_proprio dmc_walker_walk 500000 milestones || {
        log "stopping reduced queue after r2-proprio failure"
        exit 1
      }
      run_r2_cell r2-vision-walker-walk-s0 dmc_vision dmc_walker_walk 1000000 milestones || {
        log "stopping reduced queue after r2-vision failure"
        exit 1
      }
    else
      (
        gpu="$gpu_a"
        wait_for_active_pids
        analyze_existing_main_cell main-proprio-walker-walk-s0 dmc_proprio dmc_walker_walk || {
          log "stopping GPU $gpu lane after invalid main-proprio analysis"
          exit 1
        }
        run_main_cell main-vision-walker-walk-s0 dmc_vision dmc_walker_walk 1000000 milestones || {
          log "stopping GPU $gpu lane after main-vision failure"
          exit 1
        }
      ) &
      lane_a_pid=$!

      (
        gpu="$gpu_b"
        if [[ -n "${SCREEN_SECONDARY_ACTIVE_PIDS:-}" ]]; then
          wait_for_active_pids "$SCREEN_SECONDARY_ACTIVE_PIDS"
          analyze_cell r2-proprio-walker-walk-s0 r2dreamer dmc_proprio dmc_walker_walk || {
            log "stopping GPU $gpu lane after invalid resumed r2-proprio analysis"
            exit 1
          }
        else
          run_r2_cell r2-proprio-walker-walk-s0 dmc_proprio dmc_walker_walk 500000 milestones || {
            log "stopping GPU $gpu lane after r2-proprio failure"
            exit 1
          }
        fi
        run_r2_cell r2-vision-walker-walk-s0 dmc_vision dmc_walker_walk 1000000 milestones || {
          log "stopping GPU $gpu lane after r2-vision failure"
          exit 1
        }
      ) &
      lane_b_pid=$!

      lane_a_status=0
      lane_b_status=0
      wait "$lane_a_pid" || lane_a_status=$?
      wait "$lane_b_pid" || lane_b_status=$?
      log "two-GPU lanes exited: GPU $gpu_a=$lane_a_status GPU $gpu_b=$lane_b_status"
      if [[ "$lane_a_status" -ne 0 || "$lane_b_status" -ne 0 ]]; then
        exit 1
      fi
    fi
    ;;
  full)
    run_r2_cell r2-proprio-walker-walk-s0 dmc_proprio dmc_walker_walk 500000 milestones
    run_main_cell main-proprio-cheetah-run-s0 dmc_proprio dmc_cheetah_run 500000 final
    run_r2_cell r2-proprio-cheetah-run-s0 dmc_proprio dmc_cheetah_run 500000 final
    run_main_cell main-vision-walker-walk-s0 dmc_vision dmc_walker_walk 1000000 milestones
    run_r2_cell r2-vision-walker-walk-s0 dmc_vision dmc_walker_walk 1000000 milestones
    run_main_cell main-vision-cheetah-run-s0 dmc_vision dmc_cheetah_run 1000000 final
    run_r2_cell r2-vision-cheetah-run-s0 dmc_vision dmc_cheetah_run 1000000 final
    ;;
  *)
    log "unknown SCREEN_PROFILE=$profile"
    exit 2
    ;;
esac
log "screen queue finished"
