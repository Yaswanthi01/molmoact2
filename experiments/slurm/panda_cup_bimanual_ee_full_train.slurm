#!/bin/bash
#SBATCH --account=ka
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
#SBATCH --time=47:30:00

set -euo pipefail

: "${RUN_DIR:?RUN_DIR must identify the persistent training run directory}"
: "${MOLMO_REPO_ROOT:?MOLMO_REPO_ROOT must point to the repository checkout}"

mkdir -p "$RUN_DIR/jobs/$SLURM_JOB_ID" "$RUN_DIR/checkpoints" "$RUN_DIR/status"
JOB_DIR="$RUN_DIR/jobs/$SLURM_JOB_ID"
exec > >(tee -a "$JOB_DIR/stdout.log") 2> >(tee -a "$JOB_DIR/stderr.log" >&2)

date --iso-8601=seconds > "$JOB_DIR/started_at.txt"
env | sort > "$JOB_DIR/environment.txt"
scontrol show job "$SLURM_JOB_ID" > "$JOB_DIR/slurm_job.txt"

if [[ "${CHAIN_CONTINUATION:-0}" != "1" ]]; then
  : "${RACE_DIR:?RACE_DIR is required for the initial allocation race}"
  : "${RACE_ROLE:?RACE_ROLE must be preferred or fallback}"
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
SEGMENT_TRAIN_SECONDS="${SEGMENT_TRAIN_SECONDS:-162000}"
RUN_NAME="${FULL_RUN_NAME:-$(basename "$RUN_DIR")}"
SAVE_FOLDER="$RUN_DIR/checkpoints"

if (( GLOBAL_BATCH_SIZE % (GPU_COUNT * DEVICE_BATCH_SIZE) != 0 )); then
  echo "GLOBAL_BATCH_SIZE must be divisible by GPU_COUNT * DEVICE_BATCH_SIZE." >&2
  exit 2
fi
ACCUMULATION_STEPS=$((GLOBAL_BATCH_SIZE / (GPU_COUNT * DEVICE_BATCH_SIZE)))

starting_step=0
for checkpoint_dir in "$SAVE_FOLDER"/step*; do
  [[ -d "$checkpoint_dir" ]] || continue
  step_name="${checkpoint_dir##*/step}"
  if [[ "$step_name" =~ ^[0-9]+$ ]] && (( step_name > starting_step )); then
    starting_step="$step_name"
  fi
done

cat > "$JOB_DIR/training_layout.txt" <<EOF
run_name=$RUN_NAME
starting_step=$starting_step
target_step=$TRAIN_STEPS
gpu_count=$GPU_COUNT
global_batch_size=$GLOBAL_BATCH_SIZE
device_microbatch_size=$DEVICE_BATCH_SIZE
gradient_accumulation_steps=$ACCUMULATION_STEPS
checkpoint_interval=$SAVE_INTERVAL
checkpoint_folder=$SAVE_FOLDER
EOF

echo "Run: $RUN_NAME"
echo "Job: $SLURM_JOB_ID on $(hostname)"
echo "Resume step: $starting_step; target: $TRAIN_STEPS"
echo "GPUs: $GPU_COUNT; global batch: $GLOBAL_BATCH_SIZE; accumulation: $ACCUMULATION_STEPS"
echo "Checkpoint folder: $SAVE_FOLDER"
nvidia-smi

if (( starting_step >= TRAIN_STEPS )); then
  echo "Target already reached; no training needed."
  printf 'completed step%s at %s\n' "$starting_step" "$(date --iso-8601=seconds)" > "$RUN_DIR/status/completed.txt"
  exit 0
fi

cd "$MOLMO_REPO_ROOT/experiments"
torchrun --standalone --nproc-per-node="$GPU_COUNT" \
  launch_scripts/train_lerobot.py \
  allenai/MolmoAct2 \
  panda_cup_bimanual \
  --frame_loading_backend=av \
  --debug=false \
  --run_name="$RUN_NAME" \
  --wandb.group=panda-cup-bimanual-ee \
  --max_duration="$TRAIN_STEPS" \
  --scheduler.t_max="$TRAIN_STEPS" \
  --time_limit="$SEGMENT_TRAIN_SECONDS" \
  --canceled_check_interval=1 \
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

latest_step=0
for checkpoint_dir in "$SAVE_FOLDER"/step*; do
  [[ -d "$checkpoint_dir" ]] || continue
  step_name="${checkpoint_dir##*/step}"
  if [[ "$step_name" =~ ^[0-9]+$ ]] && (( step_name > latest_step )); then
    latest_step="$step_name"
  fi
done

printf '%s\t%s\t%s\t%s\t%s\n' "$SLURM_JOB_ID" "$SLURM_JOB_PARTITION" "$GPU_COUNT" "$starting_step" "$latest_step" >> "$RUN_DIR/jobs.tsv"
date --iso-8601=seconds > "$JOB_DIR/finished_at.txt"
echo "Latest completed checkpoint: step${latest_step}"

if (( latest_step < TRAIN_STEPS )); then
  echo "Submitting the next segment after job $SLURM_JOB_ID."
  next_result="$(sbatch --parsable \
    --dependency="afterok:${SLURM_JOB_ID}" \
    --job-name="panda-ee-${RUN_NAME:0:24}" \
    --partition="$SLURM_JOB_PARTITION" \
    --gres="gpu:$GPU_COUNT" \
    --output="$RUN_DIR/slurm-%j.out" \
    --error="$RUN_DIR/slurm-%j.err" \
    --export="ALL,CHAIN_CONTINUATION=1,RUN_DIR=$RUN_DIR,MOLMO_REPO_ROOT=$MOLMO_REPO_ROOT" \
    "$MOLMO_REPO_ROOT/experiments/slurm/panda_cup_bimanual_ee_full_train.slurm")"
  next_job_id="${next_result%%;*}"
  printf '%s\n' "$next_job_id" > "$RUN_DIR/status/next_job_id.txt"
  echo "Submitted continuation job $next_job_id"
else
  printf 'completed step%s at %s\n' "$latest_step" "$(date --iso-8601=seconds)" > "$RUN_DIR/status/completed.txt"
  echo "Full training completed successfully."
fi
