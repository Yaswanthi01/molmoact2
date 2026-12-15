#!/bin/bash
#SBATCH --account=ka
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail

: "${RACE_DIR:?RACE_DIR must be provided by the paired submitter}"
: "${RACE_ROLE:?RACE_ROLE must be preferred or fallback}"
: "${MOLMO_REPO_ROOT:?MOLMO_REPO_ROOT must point to the repository checkout}"

if [[ "$RACE_ROLE" != "preferred" && "$RACE_ROLE" != "fallback" ]]; then
  echo "Invalid RACE_ROLE: $RACE_ROLE" >&2
  exit 2
fi

mkdir -p "$RACE_DIR" "$MOLMO_REPO_ROOT/experiments/logs"

for _ in $(seq 1 60); do
  [[ -s "$RACE_DIR/preferred_job_id" && -s "$RACE_DIR/fallback_job_id" ]] && break
  sleep 1
done
if [[ ! -s "$RACE_DIR/preferred_job_id" || ! -s "$RACE_DIR/fallback_job_id" ]]; then
  echo "Timed out waiting for paired job IDs in $RACE_DIR" >&2
  exit 1
fi

PREFERRED_JOB_ID="$(<"$RACE_DIR/preferred_job_id")"
FALLBACK_JOB_ID="$(<"$RACE_DIR/fallback_job_id")"
DONE_FILE="$RACE_DIR/completed"

if [[ -s "$DONE_FILE" ]]; then
  echo "The paired smoke test already completed: $(<"$DONE_FILE")"
  exit 0
fi

if [[ "$RACE_ROLE" == "preferred" ]]; then
  echo "Preferred allocation started; canceling fallback job $FALLBACK_JOB_ID"
  if [[ "$FALLBACK_JOB_ID" != "$SLURM_JOB_ID" ]]; then
    scancel "$FALLBACK_JOB_ID" 2>/dev/null || true
  fi
else
  preferred_state="$(squeue -h -j "$PREFERRED_JOB_ID" -o '%T' 2>/dev/null || true)"
  if [[ "$preferred_state" == "RUNNING" || "$preferred_state" == "COMPLETING" || "$preferred_state" == "CONFIGURING" ]]; then
    echo "Preferred job $PREFERRED_JOB_ID is $preferred_state; fallback exits."
    exit 0
  fi
  echo "Preferred job is still pending; starting the fallback allocation."
fi

cd "$MOLMO_REPO_ROOT"

VENV_PATH="${MOLMO_VENV:-$MOLMO_REPO_ROOT/.venv}"
if [[ -f "$VENV_PATH/bin/activate" ]]; then
  source "$VENV_PATH/bin/activate"
elif ! python -c 'import torch' >/dev/null 2>&1; then
  echo "No usable training environment found. Set MOLMO_VENV to its path." >&2
  exit 1
fi

python experiments/scripts/analyze_bimanual_lerobot_dataset.py \
  datasets/kitalr/panda_cup_task_bimanual_ee_consistent_v3 --json

GPU_COUNT="$(python -c 'import torch; print(torch.cuda.device_count())')"
if [[ ! "$GPU_COUNT" =~ ^[0-9]+$ ]] || (( GPU_COUNT < 1 )); then
  echo "No CUDA GPUs are visible inside the allocation." >&2
  exit 1
fi

export LEROBOT_DATA_ROOT="$MOLMO_REPO_ROOT/datasets"
export MOLMO_DATA_DIR="$MOLMO_REPO_ROOT/datasets"
export LEROBOT_VIDEO_BACKEND=pyav
export HF_HOME="${HF_HOME:-$MOLMO_REPO_ROOT/.cache/huggingface}"
export WANDB_MODE="${WANDB_MODE:-online}"
export WANDB_PROJECT="${WANDB_PROJECT:-molmoact2-panda-bimanual}"
export WANDB_ENTITY="${WANDB_ENTITY:-yaswanthi2001-karlsruhe-institute-of-technology}"
export PYTORCH_ALLOC_CONF="expandable_segments:True"

SMOKE_STEPS="${SMOKE_STEPS:-20}"
RUN_NAME="panda-cup-bimanual-ee-smoke-${RACE_ROLE}-${GPU_COUNT}gpu"
CHECKPOINT_ROOT="${MOLMO_SMOKE_CHECKPOINT_ROOT:-$MOLMO_REPO_ROOT/checkpoints/smoke}"
SAVE_FOLDER="$CHECKPOINT_ROOT/$RUN_NAME-job${SLURM_JOB_ID}"
mkdir -p "$HF_HOME" "$SAVE_FOLDER"

echo "Role: $RACE_ROLE"
echo "Job: $SLURM_JOB_ID"
echo "Host: $(hostname)"
echo "GPUs: $GPU_COUNT"
echo "Steps: $SMOKE_STEPS"
echo "Output: $SAVE_FOLDER"
nvidia-smi

cd "$MOLMO_REPO_ROOT/experiments"
torchrun --standalone --nproc-per-node="$GPU_COUNT" \
  scripts/launch_bimanual_train.py \
  allenai/MolmoAct2 \
  panda_cup_bimanual \
  --frame_loading_backend=av \
  --debug=true \
  --max_duration="$SMOKE_STEPS" \
  --log_interval=1 \
  --device_batch_size=1 \
  --global_batch_size="$GPU_COUNT" \
  --num_workers=0 \
  --pin_memory=false \
  --save_folder="$SAVE_FOLDER" \
  --packing=false \
  --dynamic_seq_len=true \
  --ft_vlm=false \
  --ft_action_expert=true \
  --ft_embedding=none

printf '%s job %s completed at %s\n' "$RACE_ROLE" "$SLURM_JOB_ID" "$(date --iso-8601=seconds)" > "$DONE_FILE"
echo "Smoke test completed successfully."
