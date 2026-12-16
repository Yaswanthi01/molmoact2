#!/bin/bash
#SBATCH --account=ka
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
#SBATCH --time=47:30:00

set -euo pipefail

: "${RUN_DIR:?RUN_DIR must identify the persistent training run directory}"
: "${MOLMO_REPO_ROOT:?MOLMO_REPO_ROOT must point to the repository checkout}"
: "${RACE_DIR:?RACE_DIR is required for every allocation race}"
: "${RACE_ROLE:?RACE_ROLE must be preferred, fallback, or short}"

mkdir -p "$RUN_DIR/jobs/$SLURM_JOB_ID" "$RUN_DIR/checkpoints" "$RUN_DIR/status"
JOB_DIR="$RUN_DIR/jobs/$SLURM_JOB_ID"
exec > >(tee -a "$JOB_DIR/stdout.log") 2> >(tee -a "$JOB_DIR/stderr.log" >&2)

date --iso-8601=seconds > "$JOB_DIR/started_at.txt"
env | sort > "$JOB_DIR/environment.txt"
scontrol show job "$SLURM_JOB_ID" > "$JOB_DIR/slurm_job.txt"

if [[ -f "$RUN_DIR/run.env" ]]; then
  set -a
  # shellcheck disable=SC1091
  source "$RUN_DIR/run.env"
  set +a
fi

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
export FULL_RUN_NAME="${FULL_RUN_NAME:-$(basename "$RUN_DIR")}"
RUN_NAME="$FULL_RUN_NAME"
SAVE_FOLDER="$RUN_DIR/checkpoints"

_read_job_id_file() {
  local path="$1"
  if [[ -s "$path" ]]; then
    tr -d '[:space:]' < "$path"
  fi
}

_cancel_if_not_self() {
  local jid="${1:-}"
  if [[ -n "$jid" && "$jid" != "$SLURM_JOB_ID" ]]; then
    scancel "$jid" 2>/dev/null || true
  fi
}

for _ in $(seq 1 60); do
  if [[ -s "$RACE_DIR/preferred_job_id" && -s "$RACE_DIR/fallback_job_id" ]]; then
    if [[ "$ENABLE_SHORT_PREEMPT" != "1" || -s "$RACE_DIR/short_job_id" ]]; then
      break
    fi
  fi
  sleep 1
done
if [[ ! -s "$RACE_DIR/preferred_job_id" || ! -s "$RACE_DIR/fallback_job_id" ]]; then
  echo "Timed out waiting for paired job IDs in $RACE_DIR" >&2
  exit 1
fi

PREFERRED_JOB_ID="$(_read_job_id_file "$RACE_DIR/preferred_job_id")"
FALLBACK_JOB_ID="$(_read_job_id_file "$RACE_DIR/fallback_job_id")"
SHORT_JOB_ID="$(_read_job_id_file "$RACE_DIR/short_job_id")"

cleanup_short_state() {
  rm -f "$RACE_DIR/short_active_job_id"
  printf '%s\n' "$SLURM_JOB_ID" > "$RACE_DIR/short_finished"
  rmdir "$RACE_DIR/short_running_lock" 2>/dev/null || true
}

if [[ "$RACE_ROLE" == "preferred" || "$RACE_ROLE" == "fallback" ]]; then
  LONG_CLAIM_DIR="$RACE_DIR/long_claimed"
  if mkdir "$LONG_CLAIM_DIR" 2>/dev/null; then
    printf '%s job %s\n' "$RACE_ROLE" "$SLURM_JOB_ID" > "$LONG_CLAIM_DIR/owner"
  else
    echo "Another long allocation already claimed this segment: $(<"$LONG_CLAIM_DIR/owner")"
    exit 0
  fi

  if [[ "$RACE_ROLE" == "preferred" ]]; then
    _cancel_if_not_self "$FALLBACK_JOB_ID"
  else
    _cancel_if_not_self "$PREFERRED_JOB_ID"
  fi

  # Signal any active short worker to save a checkpoint and exit cleanly.
  printf '%s\n' "$SLURM_JOB_ID" > "$RACE_DIR/preempt_short"

  active_short_id="$(_read_job_id_file "$RACE_DIR/short_active_job_id")"
  for candidate_file in "$RACE_DIR/short_job_id" "$RACE_DIR/latest_short_job_id" "$RACE_DIR/next_short_job_id"; do
    candidate_id="$(_read_job_id_file "$candidate_file")"
    if [[ -n "$candidate_id" && "$candidate_id" != "$active_short_id" ]]; then
      _cancel_if_not_self "$candidate_id"
    fi
  done

  if [[ -n "$active_short_id" || -d "$RACE_DIR/short_running_lock" ]]; then
    echo "Waiting for active short job (${active_short_id:-unknown}) to save checkpoint and exit..."
    for wait_tick in $(seq 1 180); do
      active_short_id="$(_read_job_id_file "$RACE_DIR/short_active_job_id")"
      if [[ -f "$RACE_DIR/short_finished" && ! -d "$RACE_DIR/short_running_lock" ]]; then
        break
      fi
      if [[ -n "$active_short_id" ]]; then
        short_state="$(squeue -h -j "$active_short_id" -o '%T' 2>/dev/null || true)"
        if [[ -z "$short_state" ]]; then
          break
        fi
      elif [[ ! -d "$RACE_DIR/short_running_lock" ]]; then
        break
      fi
      if (( wait_tick % 3 == 0 )); then
        echo "Still waiting on short job ${active_short_id:-unknown} (elapsed $((wait_tick * 5))s)..."
      fi
      sleep 5
    done
  fi

  # Ensure no chained short job can start after the handoff.
  for candidate_file in "$RACE_DIR/short_job_id" "$RACE_DIR/latest_short_job_id" "$RACE_DIR/next_short_job_id"; do
    candidate_id="$(_read_job_id_file "$candidate_file")"
    _cancel_if_not_self "$candidate_id"
  done
  EFFECTIVE_TRAIN_SECONDS="$SEGMENT_TRAIN_SECONDS"
elif [[ "$RACE_ROLE" == "short" ]]; then
  if [[ -e "$RACE_DIR/long_claimed" || -e "$RACE_DIR/preempt_short" ]]; then
    echo "Long allocation already claimed this segment; short job exiting."
    exit 0
  fi
  if ! mkdir "$RACE_DIR/short_running_lock" 2>/dev/null; then
    echo "Another short allocation is already active in $RACE_DIR; exiting."
    exit 0
  fi
  rm -f "$RACE_DIR/short_finished"
  printf '%s\n' "$SLURM_JOB_ID" > "$RACE_DIR/short_active_job_id"
  printf '%s\n' "$SLURM_JOB_ID" > "$RACE_DIR/latest_short_job_id"
  trap cleanup_short_state EXIT

  if [[ -e "$RACE_DIR/long_claimed" || -e "$RACE_DIR/preempt_short" ]]; then
    echo "Long allocation claimed segment during short startup; exiting."
    exit 0
  fi
  export MOLMO_PREEMPT_FILE="$RACE_DIR/preempt_short"
  EFFECTIVE_TRAIN_SECONDS="$SHORT_SEGMENT_SECONDS"
else
  echo "Invalid RACE_ROLE: $RACE_ROLE" >&2
  exit 2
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
role=$RACE_ROLE
partition=${SLURM_JOB_PARTITION:-unknown}
starting_step=$starting_step
target_step=$TRAIN_STEPS
scheduler_t_max=$SCHEDULER_T_MAX
segment_train_seconds=$EFFECTIVE_TRAIN_SECONDS
gpu_count=$GPU_COUNT
global_batch_size=$GLOBAL_BATCH_SIZE
device_microbatch_size=$DEVICE_BATCH_SIZE
gradient_accumulation_steps=$ACCUMULATION_STEPS
checkpoint_interval=$SAVE_INTERVAL
checkpoint_folder=$SAVE_FOLDER
EOF

echo "Run: $RUN_NAME (role=$RACE_ROLE)"
echo "Job: $SLURM_JOB_ID on $(hostname)"
echo "Resume step: $starting_step; target: $TRAIN_STEPS (scheduler.t_max=$SCHEDULER_T_MAX)"
echo "GPUs: $GPU_COUNT; global batch: $GLOBAL_BATCH_SIZE; accumulation: $ACCUMULATION_STEPS; segment limit: ${EFFECTIVE_TRAIN_SECONDS}s"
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
  --scheduler.t_max="$SCHEDULER_T_MAX" \
  --time_limit="$EFFECTIVE_TRAIN_SECONDS" \
  --canceled_check_interval=1 \
  --save_interval="$SAVE_INTERVAL" \
  --save_num_checkpoints_to_keep="$SAVE_NUM_CHECKPOINTS_TO_KEEP" \
  --inf_eval_interval="$SAVE_INTERVAL" \
  --eval_interval="$SAVE_INTERVAL" \
  --log_interval=20 \
  --device_batch_size="$DEVICE_BATCH_SIZE" \
  --global_batch_size="$GLOBAL_BATCH_SIZE" \
  --num_workers=4 \
  --pin_memory="$PIN_MEMORY" \
  --data.timeout="$DATA_TIMEOUT" \
  --save_folder="$SAVE_FOLDER" \
  --packing=false \
  --dynamic_seq_len=true \
  --ft_vlm=true \
  --ft_action_expert=true \
  --ft_embedding=lm_head \
  --lora_enable=false \
  --llm_learning_rate=1e-5 \
  --vit_learning_rate=5e-6 \
  --connector_learning_rate=5e-6 \
  --action_expert_learning_rate=5e-5

latest_step=0
for checkpoint_dir in "$SAVE_FOLDER"/step*; do
  [[ -d "$checkpoint_dir" ]] || continue
  step_name="${checkpoint_dir##*/step}"
  if [[ "$step_name" =~ ^[0-9]+$ ]] && (( step_name > latest_step )); then
    latest_step="$step_name"
  fi
done

printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$SLURM_JOB_ID" "$RACE_ROLE" "${SLURM_JOB_PARTITION:-unknown}" "$GPU_COUNT" "$starting_step" "$latest_step" >> "$RUN_DIR/jobs.tsv"
date --iso-8601=seconds > "$JOB_DIR/finished_at.txt"
echo "Latest completed checkpoint: step${latest_step}"

if (( latest_step >= TRAIN_STEPS )); then
  _cancel_if_not_self "$PREFERRED_JOB_ID"
  _cancel_if_not_self "$FALLBACK_JOB_ID"
  _cancel_if_not_self "$SHORT_JOB_ID"
  rm -f "$RUN_DIR/status/next_job_ids.txt"
  printf 'completed step%s at %s\n' "$latest_step" "$(date --iso-8601=seconds)" > "$RUN_DIR/status/completed.txt"
  echo "Full training completed successfully."
  exit 0
fi

if [[ "$RACE_ROLE" == "short" ]]; then
  if [[ -e "$RACE_DIR/preempt_short" || -e "$RACE_DIR/long_claimed" ]]; then
    echo "Preempted cleanly by long allocation at step${latest_step}; handing off without chaining another short job."
    exit 0
  fi
  if (( latest_step <= starting_step )); then
    echo "Short job made no checkpoint progress (starting_step=${starting_step}, latest_step=${latest_step}); not chaining another short job (long jobs remain queued)." >&2
    exit 0
  fi

  echo "Long jobs are still pending; submitting the next short segment after job $SLURM_JOB_ID."
  next_short_result="$(sbatch --parsable \
    --dependency="afterok:${SLURM_JOB_ID}" \
    --job-name=panda-ee-next-short \
    --partition="$SHORT_PARTITIONS" \
    --gres="gpu:$SHORT_GPUS" \
    --time="$SHORT_WALL_TIME" \
    --nice="$SHORT_NICE" \
    --output="$RUN_DIR/slurm-%j.out" \
    --error="$RUN_DIR/slurm-%j.err" \
    --export="ALL,RUN_DIR=$RUN_DIR,RACE_DIR=$RACE_DIR,RACE_ROLE=short,MOLMO_REPO_ROOT=$MOLMO_REPO_ROOT" \
    "$MOLMO_REPO_ROOT/experiments/slurm/panda_cup_bimanual_ee_full_train.slurm")"
  next_short_id="${next_short_result%%;*}"
  printf '%s\n' "$next_short_id" > "$RACE_DIR/next_short_job_id"
  printf '%s\n' "$next_short_id" > "$RACE_DIR/latest_short_job_id"
  if [[ -e "$RACE_DIR/preempt_short" || -e "$RACE_DIR/long_claimed" ]]; then
    _cancel_if_not_self "$next_short_id"
    echo "Long allocation started while queuing next short job; cancelled $next_short_id."
  else
    printf '%s %s %s\n' "$PREFERRED_JOB_ID" "$FALLBACK_JOB_ID" "$next_short_id" > "$RUN_DIR/status/next_job_ids.txt"
    echo "Next short job: $next_short_id ($SHORT_GPUS GPU on $SHORT_PARTITIONS; long jobs $PREFERRED_JOB_ID,$FALLBACK_JOB_ID remain queued)"
  fi
  exit 0
fi

if (( latest_step <= starting_step )); then
  echo "No checkpoint progress made (starting_step=${starting_step}, latest_step=${latest_step}); not submitting continuation." >&2
  exit 1
fi

echo "Submitting a fresh allocation race for the next segment."
NEXT_RACE_DIR="$RUN_DIR/coordination/segment-step${latest_step}-after-${SLURM_JOB_ID}"
mkdir -p "$NEXT_RACE_DIR"

cleanup_next_race_on_error() {
  for jid in "${next_preferred_id:-}" "${next_fallback_id:-}" "${next_short_id:-}"; do
    [[ -n "$jid" ]] && scancel "$jid" 2>/dev/null || true
  done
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

next_short_id=""
if [[ "$ENABLE_SHORT_PREEMPT" == "1" ]]; then
  next_short_result="$(sbatch --parsable \
    --dependency="afterok:${SLURM_JOB_ID}" \
    --job-name=panda-ee-next-short \
    --partition="$SHORT_PARTITIONS" \
    --gres="gpu:$SHORT_GPUS" \
    --time="$SHORT_WALL_TIME" \
    --nice="$SHORT_NICE" \
    --output="$RUN_DIR/slurm-%j.out" \
    --error="$RUN_DIR/slurm-%j.err" \
    --export="ALL,RUN_DIR=$RUN_DIR,RACE_DIR=$NEXT_RACE_DIR,RACE_ROLE=short,MOLMO_REPO_ROOT=$MOLMO_REPO_ROOT" \
    "$MOLMO_REPO_ROOT/experiments/slurm/panda_cup_bimanual_ee_full_train.slurm")"
  next_short_id="${next_short_result%%;*}"
  printf '%s\n' "$next_short_id" > "$NEXT_RACE_DIR/short_job_id"
  printf '%s\n' "$next_short_id" > "$NEXT_RACE_DIR/latest_short_job_id"
fi
trap - ERR

if [[ ! -f "$RUN_DIR/segment_races.tsv" ]]; then
  printf 'after_step\tpreferred_job_id\tfallback_job_id\tshort_job_id\trace_dir\n' > "$RUN_DIR/segment_races.tsv"
fi
printf '%s\t%s\t%s\t%s\t%s\n' "$latest_step" "$next_preferred_id" "$next_fallback_id" "${next_short_id:--}" "$NEXT_RACE_DIR" >> "$RUN_DIR/segment_races.tsv"

next_ids="$next_preferred_id $next_fallback_id"
[[ -n "$next_short_id" ]] && next_ids="$next_ids $next_short_id"
printf '%s\n' "$next_ids" > "$RUN_DIR/status/next_job_ids.txt"
echo "Next preferred job: $next_preferred_id ($PREFERRED_GPUS GPUs on $PREFERRED_PARTITIONS)"
echo "Next fallback job: $next_fallback_id ($FALLBACK_GPUS GPU on $FALLBACK_PARTITIONS, nice=$FALLBACK_NICE)"
if [[ -n "$next_short_id" ]]; then
  echo "Next short job: $next_short_id ($SHORT_GPUS GPU on $SHORT_PARTITIONS, preemptible by long)"
fi
