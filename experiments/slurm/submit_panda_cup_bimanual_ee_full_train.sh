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

PREFERRED_GPUS="${PREFERRED_GPUS:-2}"
FALLBACK_GPUS="${FALLBACK_GPUS:-1}"
FALLBACK_NICE="${FALLBACK_NICE:-10000}"
LONG_PARTITIONS="${LONG_PARTITIONS:-gpu_h100,gpu_h100_il}"

cat > "$RUN_DIR/run.env" <<EOF
FULL_RUN_NAME=$RUN_NAME
TRAIN_STEPS=${TRAIN_STEPS:-50000}
SAVE_INTERVAL=${SAVE_INTERVAL:-5000}
GLOBAL_BATCH_SIZE=${GLOBAL_BATCH_SIZE:-32}
DEVICE_BATCH_SIZE=${DEVICE_BATCH_SIZE:-1}
SEGMENT_TRAIN_SECONDS=${SEGMENT_TRAIN_SECONDS:-162000}
LONG_PARTITIONS=$LONG_PARTITIONS
PREFERRED_GPUS=$PREFERRED_GPUS
FALLBACK_GPUS=$FALLBACK_GPUS
GIT_COMMIT=$(git -C "$REPO_ROOT" rev-parse HEAD)
SUBMITTED_AT=$(date --iso-8601=seconds)
EOF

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
  --partition="$LONG_PARTITIONS" \
  --gres="gpu:$PREFERRED_GPUS" \
  --output="$RUN_DIR/slurm-%j.out" \
  --error="$RUN_DIR/slurm-%j.err" \
  --export="ALL,RUN_DIR=$RUN_DIR,RACE_DIR=$RACE_DIR,RACE_ROLE=preferred,MOLMO_REPO_ROOT=$REPO_ROOT" \
  "$WORKER")"
preferred_job_id="${preferred_result%%;*}"
printf '%s\n' "$preferred_job_id" > "$RACE_DIR/preferred_job_id"

fallback_result="$(sbatch --parsable \
  --job-name=panda-ee-full-fallback \
  --partition="$LONG_PARTITIONS" \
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
  "$preferred_job_id" "$PREFERRED_GPUS" "$LONG_PARTITIONS" \
  "$fallback_job_id" "$FALLBACK_GPUS" "$LONG_PARTITIONS" > "$RUN_DIR/submitted_jobs.tsv"

echo "Created training run: $RUN_NAME"
echo "Run directory: $RUN_DIR"
echo "Preferred job: $preferred_job_id ($PREFERRED_GPUS GPUs)"
echo "Fallback job:  $fallback_job_id ($FALLBACK_GPUS GPU, lower priority)"
echo "Everything for this run stays together in $RUN_DIR"
echo "Monitor with: squeue -j $preferred_job_id,$fallback_job_id"
