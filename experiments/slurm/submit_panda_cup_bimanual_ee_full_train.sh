#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
WORKER="$SCRIPT_DIR/panda_cup_bimanual_ee_full_train.slurm"

command -v sbatch >/dev/null 2>&1 || { echo "sbatch is not available." >&2; exit 1; }
command -v scancel >/dev/null 2>&1 || { echo "scancel is not available." >&2; exit 1; }

RUN_NAME="${FULL_RUN_NAME:-panda-cup-bimanual-ee-fft-bs64-$(date +%Y%m%d-%H%M%S)}"
RUN_ROOT="${MOLMO_RUN_ROOT:-$HOME/molmoact2-runs}"
RUN_DIR="$RUN_ROOT/$RUN_NAME"
RESUME_EXISTING="${RESUME_EXISTING:-0}"

if [[ "$RESUME_EXISTING" == "1" ]]; then
  if [[ ! -d "$RUN_DIR" ]]; then
    echo "Cannot resume; run directory does not exist: $RUN_DIR" >&2
    exit 1
  fi
  REQUESTED_TRAIN_STEPS="${TRAIN_STEPS:-}"
  REQUESTED_SCHEDULER_T_MAX="${SCHEDULER_T_MAX:-}"
  REQUESTED_ENABLE_SHORT="${ENABLE_SHORT_PREEMPT:-}"
  if [[ -f "$RUN_DIR/run.env" ]]; then
    set -a
    # shellcheck disable=SC1091
    source "$RUN_DIR/run.env"
    set +a
  fi
  [[ -n "$REQUESTED_TRAIN_STEPS" ]] && TRAIN_STEPS="$REQUESTED_TRAIN_STEPS"
  [[ -n "$REQUESTED_SCHEDULER_T_MAX" ]] && SCHEDULER_T_MAX="$REQUESTED_SCHEDULER_T_MAX"
  [[ -n "$REQUESTED_ENABLE_SHORT" ]] && ENABLE_SHORT_PREEMPT="$REQUESTED_ENABLE_SHORT"
  rm -f "$RUN_DIR/status/completed.txt"
  RACE_DIR="$RUN_DIR/coordination/resume-$(date +%Y%m%d-%H%M%S)"
else
  if [[ -e "$RUN_DIR" ]]; then
    echo "Run directory already exists: $RUN_DIR (pass RESUME_EXISTING=1 to continue it)" >&2
    exit 1
  fi
  RACE_DIR="$RUN_DIR/coordination"
fi

mkdir -p "$RACE_DIR" "$RUN_DIR/jobs" "$RUN_DIR/checkpoints" "$RUN_DIR/status"

export FULL_RUN_NAME="$RUN_NAME"
export TRAIN_STEPS="${TRAIN_STEPS:-30000}"
export SCHEDULER_T_MAX="${SCHEDULER_T_MAX:-80000}"
export SAVE_INTERVAL="${SAVE_INTERVAL:-6000}"
export SAVE_NUM_CHECKPOINTS_TO_KEEP="${SAVE_NUM_CHECKPOINTS_TO_KEEP:-20}"
export GLOBAL_BATCH_SIZE="${GLOBAL_BATCH_SIZE:-64}"
export DEVICE_BATCH_SIZE="${DEVICE_BATCH_SIZE:-2}"
export PIN_MEMORY="${PIN_MEMORY:-true}"
export DATA_TIMEOUT="${DATA_TIMEOUT:-900}"
export SEGMENT_TRAIN_SECONDS="${SEGMENT_TRAIN_SECONDS:-162000}"
export PREFERRED_GPUS="${PREFERRED_GPUS:-2}"
export FALLBACK_GPUS="${FALLBACK_GPUS:-1}"
export FALLBACK_NICE="${FALLBACK_NICE:-10000}"
export PREFERRED_PARTITIONS="${PREFERRED_PARTITIONS:-gpu_h100,gpu_h100_il,gpu_a100_il}"
export FALLBACK_PARTITIONS="${FALLBACK_PARTITIONS:-gpu_h100,gpu_h100_il,gpu_a100_il}"
export ENABLE_SHORT_PREEMPT="${ENABLE_SHORT_PREEMPT:-1}"
export SHORT_GPUS="${SHORT_GPUS:-1}"
export SHORT_NICE="${SHORT_NICE:-20000}"
export SHORT_PARTITIONS="${SHORT_PARTITIONS:-gpu_h100_short,gpu_a100_short}"
export SHORT_WALL_TIME="${SHORT_WALL_TIME:-00:30:00}"
export SHORT_SEGMENT_SECONDS="${SHORT_SEGMENT_SECONDS:-1200}"

{
  printf 'FULL_RUN_NAME=%q\n' "$FULL_RUN_NAME"
  printf 'TRAIN_STEPS=%q\n' "$TRAIN_STEPS"
  printf 'SCHEDULER_T_MAX=%q\n' "$SCHEDULER_T_MAX"
  printf 'SAVE_INTERVAL=%q\n' "$SAVE_INTERVAL"
  printf 'SAVE_NUM_CHECKPOINTS_TO_KEEP=%q\n' "$SAVE_NUM_CHECKPOINTS_TO_KEEP"
  printf 'GLOBAL_BATCH_SIZE=%q\n' "$GLOBAL_BATCH_SIZE"
  printf 'DEVICE_BATCH_SIZE=%q\n' "$DEVICE_BATCH_SIZE"
  printf 'PIN_MEMORY=%q\n' "$PIN_MEMORY"
  printf 'DATA_TIMEOUT=%q\n' "$DATA_TIMEOUT"
  printf 'SEGMENT_TRAIN_SECONDS=%q\n' "$SEGMENT_TRAIN_SECONDS"
  printf 'PREFERRED_PARTITIONS=%q\n' "$PREFERRED_PARTITIONS"
  printf 'FALLBACK_PARTITIONS=%q\n' "$FALLBACK_PARTITIONS"
  printf 'PREFERRED_GPUS=%q\n' "$PREFERRED_GPUS"
  printf 'FALLBACK_GPUS=%q\n' "$FALLBACK_GPUS"
  printf 'FALLBACK_NICE=%q\n' "$FALLBACK_NICE"
  printf 'ENABLE_SHORT_PREEMPT=%q\n' "$ENABLE_SHORT_PREEMPT"
  printf 'SHORT_GPUS=%q\n' "$SHORT_GPUS"
  printf 'SHORT_NICE=%q\n' "$SHORT_NICE"
  printf 'SHORT_PARTITIONS=%q\n' "$SHORT_PARTITIONS"
  printf 'SHORT_WALL_TIME=%q\n' "$SHORT_WALL_TIME"
  printf 'SHORT_SEGMENT_SECONDS=%q\n' "$SHORT_SEGMENT_SECONDS"
  printf 'GIT_COMMIT=%q\n' "$(git -C "$REPO_ROOT" rev-parse HEAD)"
  printf 'SUBMITTED_AT=%q\n' "$(date --iso-8601=seconds)"
} > "$RUN_DIR/run.env"

bash "$SCRIPT_DIR/show_gpu_availability.sh" > "$RUN_DIR/cluster_snapshot_at_submit.txt" 2>&1 || true
git -C "$REPO_ROOT" status --short > "$RUN_DIR/git_status_at_submit.txt"

cleanup_on_error() {
  for jid in "${preferred_job_id:-}" "${fallback_job_id:-}" "${short_job_id:-}"; do
    [[ -n "$jid" ]] && scancel "$jid" 2>/dev/null || true
  done
}
trap cleanup_on_error ERR

preferred_result="$(sbatch --parsable \
  --job-name=panda-ee-full-preferred \
  --partition="$PREFERRED_PARTITIONS" \
  --gres="gpu:$PREFERRED_GPUS" \
  --output="$RUN_DIR/slurm-%j.out" \
  --error="$RUN_DIR/slurm-%j.err" \
  --export="ALL,RUN_DIR=$RUN_DIR,RACE_DIR=$RACE_DIR,RACE_ROLE=preferred,MOLMO_REPO_ROOT=$REPO_ROOT" \
  "$WORKER")"
preferred_job_id="${preferred_result%%;*}"
printf '%s\n' "$preferred_job_id" > "$RACE_DIR/preferred_job_id"

fallback_result="$(sbatch --parsable \
  --job-name=panda-ee-full-fallback \
  --partition="$FALLBACK_PARTITIONS" \
  --gres="gpu:$FALLBACK_GPUS" \
  --nice="$FALLBACK_NICE" \
  --output="$RUN_DIR/slurm-%j.out" \
  --error="$RUN_DIR/slurm-%j.err" \
  --export="ALL,RUN_DIR=$RUN_DIR,RACE_DIR=$RACE_DIR,RACE_ROLE=fallback,MOLMO_REPO_ROOT=$REPO_ROOT" \
  "$WORKER")"
fallback_job_id="${fallback_result%%;*}"
printf '%s\n' "$fallback_job_id" > "$RACE_DIR/fallback_job_id"

short_job_id=""
if [[ "$ENABLE_SHORT_PREEMPT" == "1" ]]; then
  short_result="$(sbatch --parsable \
    --job-name=panda-ee-full-short \
    --partition="$SHORT_PARTITIONS" \
    --gres="gpu:$SHORT_GPUS" \
    --time="$SHORT_WALL_TIME" \
    --nice="$SHORT_NICE" \
    --output="$RUN_DIR/slurm-%j.out" \
    --error="$RUN_DIR/slurm-%j.err" \
    --export="ALL,RUN_DIR=$RUN_DIR,RACE_DIR=$RACE_DIR,RACE_ROLE=short,MOLMO_REPO_ROOT=$REPO_ROOT" \
    "$WORKER")"
  short_job_id="${short_result%%;*}"
  printf '%s\n' "$short_job_id" > "$RACE_DIR/short_job_id"
  printf '%s\n' "$short_job_id" > "$RACE_DIR/latest_short_job_id"
fi
trap - ERR

if [[ "$RESUME_EXISTING" != "1" ]]; then
  {
    printf 'role\tjob_id\tgpus\tpartitions\n'
    printf 'preferred\t%s\t%s\t%s\n' "$preferred_job_id" "$PREFERRED_GPUS" "$PREFERRED_PARTITIONS"
    printf 'fallback\t%s\t%s\t%s\n' "$fallback_job_id" "$FALLBACK_GPUS" "$FALLBACK_PARTITIONS"
    if [[ -n "$short_job_id" ]]; then
      printf 'short\t%s\t%s\t%s\n' "$short_job_id" "$SHORT_GPUS" "$SHORT_PARTITIONS"
    fi
  } > "$RUN_DIR/submitted_jobs.tsv"
fi

resume_from_step=0
for checkpoint_dir in "$RUN_DIR/checkpoints"/step*; do
  [[ -d "$checkpoint_dir" ]] || continue
  step_name="${checkpoint_dir##*/step}"
  if [[ "$step_name" =~ ^[0-9]+$ ]] && (( step_name > resume_from_step )); then
    resume_from_step="$step_name"
  fi
done
if [[ ! -f "$RUN_DIR/segment_races.tsv" ]]; then
  printf 'after_step\tpreferred_job_id\tfallback_job_id\tshort_job_id\trace_dir\n' > "$RUN_DIR/segment_races.tsv"
fi
printf '%s\t%s\t%s\t%s\t%s\n' "$resume_from_step" "$preferred_job_id" "$fallback_job_id" "${short_job_id:--}" "$RACE_DIR" >> "$RUN_DIR/segment_races.tsv"

active_ids="$preferred_job_id $fallback_job_id"
squeue_ids="$preferred_job_id,$fallback_job_id"
if [[ -n "$short_job_id" ]]; then
  active_ids="$active_ids $short_job_id"
  squeue_ids="$squeue_ids,$short_job_id"
fi
printf '%s\n' "$active_ids" > "$RUN_DIR/status/next_job_ids.txt"

if [[ "$RESUME_EXISTING" == "1" ]]; then
  echo "Resumed training run: $RUN_NAME (from step${resume_from_step} -> step${TRAIN_STEPS}, scheduler.t_max=${SCHEDULER_T_MAX})"
else
  echo "Created training run: $RUN_NAME (step0 -> step${TRAIN_STEPS}, scheduler.t_max=${SCHEDULER_T_MAX})"
fi
echo "Run directory: $RUN_DIR"
echo "Preferred job: $preferred_job_id ($PREFERRED_GPUS GPUs on $PREFERRED_PARTITIONS)"
echo "Fallback job:  $fallback_job_id ($FALLBACK_GPUS GPU on $FALLBACK_PARTITIONS, nice=$FALLBACK_NICE)"
if [[ -n "$short_job_id" ]]; then
  echo "Short job:     $short_job_id ($SHORT_GPUS GPU on $SHORT_PARTITIONS, time=$SHORT_WALL_TIME, preemptible by long)"
fi
echo "Everything for this run stays together in $RUN_DIR"
echo "Monitor with: squeue -j $squeue_ids"
