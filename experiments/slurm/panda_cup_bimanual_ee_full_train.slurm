#!/bin/bash
#SBATCH --account=ka
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
#SBATCH --time=47:30:00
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
CLAIM_DIR="$RACE_DIR/claimed"

if mkdir "$CLAIM_DIR" 2>/dev/null; then
  printf '%s job %s\n' "$RACE_ROLE" "$SLURM_JOB_ID" > "$CLAIM_DIR/owner"
else
  echo "Another allocation already claimed this run: $(<"$CLAIM_DIR/owner")"
  exit 0
fi

if [[ "$RACE_ROLE" == "preferred" ]]; then
  scancel "$FALLBACK_JOB_ID" 2>/dev/null || true
else
  scancel "$PREFERRED_JOB_ID" 2>/dev/null || true
fi

cd "$MOLMO_REPO_ROOT"

VENV_PATH="${MOLMO_VENV:-$MOLMO_REPO_ROOT/.venv}"
if [[ -f "$VENV_PATH/bin/activate" ]]; then
  source "$VENV_PATH/bin/activate"
else
  echo "Training environment not found at $VENV_PATH" >&2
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

TRAIN_STEPS="${TRAIN_STEPS:-50000}"
SAVE_INTERVAL="${SAVE_INTERVAL:-5000}"
GLOBAL_BATCH_SIZE="${GLOBAL_BATCH_SIZE:-32}"
DEVICE_BATCH_SIZE="${DEVICE_BATCH_SIZE:-1}"
RUN_NAME="${FULL_RUN_NAME:-panda-cup-bimanual-ee-50k}-${RACE_ROLE}-${GPU_COUNT}gpu"
CHECKPOINT_ROOT="${MOLMO_FULL_CHECKPOINT_ROOT:-$MOLMO_REPO_ROOT/checkpoints/full}"
SAVE_FOLDER="$CHECKPOINT_ROOT/$RUN_NAME"
mkdir -p "$HF_HOME" "$SAVE_FOLDER"

if (( GLOBAL_BATCH_SIZE % (GPU_COUNT * DEVICE_BATCH_SIZE) != 0 )); then
  echo "GLOBAL_BATCH_SIZE must be divisible by GPU_COUNT * DEVICE_BATCH_SIZE." >&2
  exit 2
fi
ACCUMULATION_STEPS=$((GLOBAL_BATCH_SIZE / (GPU_COUNT * DEVICE_BATCH_SIZE)))

echo "Role: $RACE_ROLE"
echo "Job: $SLURM_JOB_ID"
echo "Host: $(hostname)"
echo "GPUs: $GPU_COUNT"
echo "Steps: $TRAIN_STEPS"
echo "Global batch size: $GLOBAL_BATCH_SIZE"
echo "Device microbatch size: $DEVICE_BATCH_SIZE"
echo "Effective gradient accumulation steps: $ACCUMULATION_STEPS"
echo "Checkpoint interval: $SAVE_INTERVAL"
echo "Output: $SAVE_FOLDER"
nvidia-smi

cd "$MOLMO_REPO_ROOT/experiments"
torchrun --standalone --nproc-per-node="$GPU_COUNT" \
  launch_scripts/train_lerobot.py \
  allenai/MolmoAct2 \
  panda_cup_bimanual \
  --frame_loading_backend=av \
  --debug=false \
  --max_duration="$TRAIN_STEPS" \
  --save_interval="$SAVE_INTERVAL" \
  --save_num_checkpoints_to_keep=-1 \
  --inf_eval_interval="$SAVE_INTERVAL" \
  --eval_interval="$SAVE_INTERVAL" \
  --log_interval=20 \
  --device_batch_size="$DEVICE_BATCH_SIZE" \
  --global_batch_size="$GLOBAL_BATCH_SIZE" \
  --num_workers=4 \
  --pin_memory=false \
  --save_folder="$SAVE_FOLDER" \
  --packing=false \
  --dynamic_seq_len=true \
  --ft_vlm=false \
  --ft_action_expert=true \
  --ft_embedding=none

printf '%s job %s completed at %s\n' "$RACE_ROLE" "$SLURM_JOB_ID" "$(date --iso-8601=seconds)" \
  > "$RACE_DIR/completed"
echo "Full training completed successfully."
