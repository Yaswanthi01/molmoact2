#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
WORKER="$SCRIPT_DIR/panda_cup_bimanual_ee_full_train.slurm"

command -v sbatch >/dev/null 2>&1 || { echo "sbatch is not available." >&2; exit 1; }
command -v scancel >/dev/null 2>&1 || { echo "scancel is not available." >&2; exit 1; }

RUN_NAME="${FULL_RUN_NAME:-panda-cup-bimanual-ee-50k-bs32-$(date +%Y%m%d-%H%M%S)}"
RUN_ROOT="${MOLMO_RUN_ROOT:-$HOME/molmoact2-runs}"
RUN_DIR="$RUN_ROOT/$RUN_NAME"
if [[ -e "$RUN_DIR" ]]; then
  echo "Run directory already exists: $RUN_DIR" >&2
  exit 1
fi

RACE_DIR="$RUN_DIR/coordination"
mkdir -p "$RACE_DIR" "$RUN_DIR/jobs" "$RUN_DIR/checkpoints" "$RUN_DIR/status"

export FULL_RUN_NAME="$RUN_NAME"
export TRAIN_STEPS="${TRAIN_STEPS:-50000}"
export SAVE_INTERVAL="${SAVE_INTERVAL:-5000}"
export GLOBAL_BATCH_SIZE="${GLOBAL_BATCH_SIZE:-32}"
export DEVICE_BATCH_SIZE="${DEVICE_BATCH_SIZE:-1}"
export SEGMENT_TRAIN_SECONDS="${SEGMENT_TRAIN_SECONDS:-162000}"
export PREFERRED_GPUS="${PREFERRED_GPUS:-2}"
export FALLBACK_GPUS="${FALLBACK_GPUS:-1}"
export FALLBACK_NICE="${FALLBACK_NICE:-10000}"
export PREFERRED_PARTITIONS="${PREFERRED_PARTITIONS:-gpu_h100,gpu_h100_il}"
export FALLBACK_PARTITIONS="${FALLBACK_PARTITIONS:-gpu_h100,gpu_h100_il,gpu_a100_il}"

{
  printf 'FULL_RUN_NAME=%q\n' "$FULL_RUN_NAME"
  printf 'TRAIN_STEPS=%q\n' "$TRAIN_STEPS"
  printf 'SAVE_INTERVAL=%q\n' "$SAVE_INTERVAL"
  printf 'GLOBAL_BATCH_SIZE=%q\n' "$GLOBAL_BATCH_SIZE"
  printf 'DEVICE_BATCH_SIZE=%q\n' "$DEVICE_BATCH_SIZE"
  printf 'SEGMENT_TRAIN_SECONDS=%q\n' "$SEGMENT_TRAIN_SECONDS"
  printf 'PREFERRED_PARTITIONS=%q\n' "$PREFERRED_PARTITIONS"
  printf 'FALLBACK_PARTITIONS=%q\n' "$FALLBACK_PARTITIONS"
  printf 'PREFERRED_GPUS=%q\n' "$PREFERRED_GPUS"
  printf 'FALLBACK_GPUS=%q\n' "$FALLBACK_GPUS"
  printf 'FALLBACK_NICE=%q\n' "$FALLBACK_NICE"
  printf 'GIT_COMMIT=%q\n' "$(git -C "$REPO_ROOT" rev-parse HEAD)"
  printf 'SUBMITTED_AT=%q\n' "$(date --iso-8601=seconds)"
} > "$RUN_DIR/run.env"

bash "$SCRIPT_DIR/show_gpu_availability.sh" > "$RUN_DIR/cluster_snapshot_at_submit.txt" 2>&1 || true
git -C "$REPO_ROOT" status --short > "$RUN_DIR/git_status_at_submit.txt"

cleanup_on_error() {
  if [[ -n "${preferred_job_id:-}" ]]; then
    scancel "$preferred_job_id" 2>/dev/null || true
  fi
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
trap - ERR

printf 'role\tjob_id\tgpus\tpartitions\npreferred\t%s\t%s\t%s\nfallback\t%s\t%s\t%s\n' \
  "$preferred_job_id" "$PREFERRED_GPUS" "$PREFERRED_PARTITIONS" \
  "$fallback_job_id" "$FALLBACK_GPUS" "$FALLBACK_PARTITIONS" > "$RUN_DIR/submitted_jobs.tsv"
printf 'after_step\tpreferred_job_id\tfallback_job_id\trace_dir\n0\t%s\t%s\t%s\n' \
  "$preferred_job_id" "$fallback_job_id" "$RACE_DIR" > "$RUN_DIR/segment_races.tsv"
printf '%s %s\n' "$preferred_job_id" "$fallback_job_id" > "$RUN_DIR/status/next_job_ids.txt"

echo "Created training run: $RUN_NAME"
echo "Run directory: $RUN_DIR"
echo "Preferred job: $preferred_job_id ($PREFERRED_GPUS GPUs on $PREFERRED_PARTITIONS)"
echo "Fallback job:  $fallback_job_id ($FALLBACK_GPUS GPU on $FALLBACK_PARTITIONS, nice=$FALLBACK_NICE)"
echo "Everything for this run stays together in $RUN_DIR"
echo "Monitor with: squeue -j $preferred_job_id,$fallback_job_id"
