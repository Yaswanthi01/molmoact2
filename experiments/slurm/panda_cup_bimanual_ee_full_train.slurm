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

: "${RACE_DIR:?RACE_DIR is required for every allocation race}"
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
  echo "Another allocation already claimed this segment: $(<"$CLAIM_DIR/owner")"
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

if [[ -f "$RUN_DIR/run.env" ]]; then
  set -a
  # shellcheck disable=SC1091
  source "$RUN_DIR/run.env"
  set +a
fi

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
export FULL_RUN_NAME="${FULL_RUN_NAME:-$(basename "$RUN_DIR")}"
RUN_NAME="$FULL_RUN_NAME"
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
  rm -f "$RUN_DIR/status/next_job_ids.txt"
  printf 'completed step%s at %s\n' "$starting_step" "$(date --iso-8601=seconds)" > "$RUN_DIR/status/completed.txt"
  exit 0
fi

cd "$MOLMO_REPO_ROOT/experiments"
torchrun --standalone --nproc-per-node="$GPU_COUNT" \
  scripts/launch_bimanual_train.py \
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
  if (( latest_step <= starting_step )); then
    echo "No checkpoint progress made (starting_step=${starting_step}, latest_step=${latest_step}); not submitting continuation." >&2
    exit 1
  fi

  echo "Submitting a fresh allocation race for the next segment."
  NEXT_RACE_DIR="$RUN_DIR/coordination/segment-step${latest_step}-after-${SLURM_JOB_ID}"
  mkdir -p "$NEXT_RACE_DIR"

  cleanup_next_race_on_error() {
    if [[ -n "${next_preferred_id:-}" ]]; then
      scancel "$next_preferred_id" 2>/dev/null || true
    fi
  }
  trap cleanup_next_race_on_error ERR

  next_preferred_result="$(sbatch --parsable \
    --dependency="afterok:${SLURM_JOB_ID}" \
    --job-name=panda-ee-next-preferred \
    --partition="$PREFERRED_PARTITIONS" \
    --gres="gpu:$PREFERRED_GPUS" \
    --output="$RUN_DIR/slurm-%j.out" \
    --error="$RUN_DIR/slurm-%j.err" \
    --export="ALL,RUN_DIR=$RUN_DIR,RACE_DIR=$NEXT_RACE_DIR,RACE_ROLE=preferred,MOLMO_REPO_ROOT=$MOLMO_REPO_ROOT" \
    "$MOLMO_REPO_ROOT/experiments/slurm/panda_cup_bimanual_ee_full_train.slurm")"
  next_preferred_id="${next_preferred_result%%;*}"
  printf '%s\n' "$next_preferred_id" > "$NEXT_RACE_DIR/preferred_job_id"

  next_fallback_result="$(sbatch --parsable \
    --dependency="afterok:${SLURM_JOB_ID}" \
    --job-name=panda-ee-next-fallback \
    --partition="$FALLBACK_PARTITIONS" \
    --gres="gpu:$FALLBACK_GPUS" \
    --nice="$FALLBACK_NICE" \
    --output="$RUN_DIR/slurm-%j.out" \
    --error="$RUN_DIR/slurm-%j.err" \
    --export="ALL,RUN_DIR=$RUN_DIR,RACE_DIR=$NEXT_RACE_DIR,RACE_ROLE=fallback,MOLMO_REPO_ROOT=$MOLMO_REPO_ROOT" \
    "$MOLMO_REPO_ROOT/experiments/slurm/panda_cup_bimanual_ee_full_train.slurm")"
  next_fallback_id="${next_fallback_result%%;*}"
  printf '%s\n' "$next_fallback_id" > "$NEXT_RACE_DIR/fallback_job_id"
  trap - ERR

  if [[ ! -f "$RUN_DIR/segment_races.tsv" ]]; then
    printf 'after_step\tpreferred_job_id\tfallback_job_id\trace_dir\n' > "$RUN_DIR/segment_races.tsv"
  fi
  printf '%s\t%s\t%s\t%s\n' "$latest_step" "$next_preferred_id" "$next_fallback_id" "$NEXT_RACE_DIR" >> "$RUN_DIR/segment_races.tsv"
  printf '%s %s\n' "$next_preferred_id" "$next_fallback_id" > "$RUN_DIR/status/next_job_ids.txt"
  echo "Next preferred job: $next_preferred_id ($PREFERRED_GPUS GPUs on $PREFERRED_PARTITIONS)"
  echo "Next fallback job: $next_fallback_id ($FALLBACK_GPUS GPU on $FALLBACK_PARTITIONS, nice=$FALLBACK_NICE)"
else
  rm -f "$RUN_DIR/status/next_job_ids.txt"
  printf 'completed step%s at %s\n' "$latest_step" "$(date --iso-8601=seconds)" > "$RUN_DIR/status/completed.txt"
  echo "Full training completed successfully."
fi
