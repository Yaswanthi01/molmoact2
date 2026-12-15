#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
WORKER="$SCRIPT_DIR/panda_cup_bimanual_ee_full_train.slurm"

command -v sbatch >/dev/null 2>&1 || { echo "sbatch is not available." >&2; exit 1; }
command -v scancel >/dev/null 2>&1 || { echo "scancel is not available." >&2; exit 1; }

PAIR_NAME="${PAIR_NAME:-panda-cup-ee-full-$(date +%Y%m%d-%H%M%S)}"
RACE_ROOT="${RACE_ROOT:-$HOME/.cache/molmoact2-slurm-races}"
RACE_DIR="$RACE_ROOT/$PAIR_NAME"
mkdir -p "$RACE_DIR" "$REPO_ROOT/experiments/logs"
cd "$REPO_ROOT/experiments"

PREFERRED_GPUS="${PREFERRED_GPUS:-4}"
FALLBACK_GPUS="${FALLBACK_GPUS:-1}"
FALLBACK_NICE="${FALLBACK_NICE:-10000}"
LONG_PARTITIONS="${LONG_PARTITIONS:-gpu_h100,gpu_h100_il}"

cleanup_on_error() {
  if [[ -n "${preferred_job_id:-}" ]]; then
    scancel "$preferred_job_id" 2>/dev/null || true
  fi
}
trap cleanup_on_error ERR

preferred_result="$(sbatch --parsable \
  --job-name=panda-ee-full-4gpu \
  --partition="$LONG_PARTITIONS" \
  --gres="gpu:$PREFERRED_GPUS" \
  --export="ALL,RACE_DIR=$RACE_DIR,RACE_ROLE=preferred,MOLMO_REPO_ROOT=$REPO_ROOT" \
  "$WORKER")"
preferred_job_id="${preferred_result%%;*}"
printf '%s\n' "$preferred_job_id" > "$RACE_DIR/preferred_job_id"

fallback_result="$(sbatch --parsable \
  --job-name=panda-ee-full-1gpu \
  --partition="$LONG_PARTITIONS" \
  --gres="gpu:$FALLBACK_GPUS" \
  --nice="$FALLBACK_NICE" \
  --export="ALL,RACE_DIR=$RACE_DIR,RACE_ROLE=fallback,MOLMO_REPO_ROOT=$REPO_ROOT" \
  "$WORKER")"
fallback_job_id="${fallback_result%%;*}"
printf '%s\n' "$fallback_job_id" > "$RACE_DIR/fallback_job_id"

trap - ERR

echo "Submitted full-training allocation race: $PAIR_NAME"
echo "  preferred: $preferred_job_id ($PREFERRED_GPUS GPUs; $LONG_PARTITIONS)"
echo "  fallback:  $fallback_job_id ($FALLBACK_GPUS GPU; $LONG_PARTITIONS)"
echo "  fallback nice: $FALLBACK_NICE (lower scheduler priority than preferred)"
echo "  steps:     ${TRAIN_STEPS:-50000}"
echo "  batch:     ${GLOBAL_BATCH_SIZE:-32}"
echo "  save every:${SAVE_INTERVAL:-5000} steps"
echo "  state:     $RACE_DIR"
echo
echo "The first allocation to start claims the run and cancels its peer."
echo "Monitor with: squeue -j $preferred_job_id,$fallback_job_id"
echo "Cancel both with: scancel $preferred_job_id $fallback_job_id"
