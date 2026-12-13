#!/usr/bin/env bash

set -Eeuo pipefail

REMOTE_HOST="${REMOTE_HOST:-ka_ugqju@uc3.scc.kit.edu}"
REMOTE_WORKSPACE="${REMOTE_WORKSPACE:-/pfs/work9/workspace/scratch/ka_ugqju-molmoact2-checkpoints}"
REMOTE_CHECKPOINTS="$REMOTE_WORKSPACE/checkpoints"
REMOTE_HF_ROOT="$REMOTE_WORKSPACE/hf_checkpoints"
REMOTE_LOG_ROOT="$REMOTE_WORKSPACE/logs/hf_conversion_gpu"

LOCAL_BASE="${LOCAL_BASE:-/tmp/molmoact2-hf-stream-$USER}"
LOCAL_CHECKPOINTS="$LOCAL_BASE/checkpoints"
LOCAL_HF_ROOT="$LOCAL_BASE/hf_checkpoints"
LOCAL_LOG_ROOT="$LOCAL_BASE/logs"

SSH_CONTROL_PATH="${SSH_CONTROL_PATH:-/tmp/molmoact2-kit-${USER}.sock}"
START_INDEX="${START_INDEX:-0}"
END_INDEX="${END_INDEX:-39}"
TRANSFER_WORKERS="${TRANSFER_WORKERS:-8}"
TRANSFER_METHOD="${TRANSFER_METHOD:-scp}"

if [[ "$LOCAL_BASE" != /tmp/* ]]; then
  echo "LOCAL_BASE must be a dedicated directory below /tmp: $LOCAL_BASE" >&2
  exit 1
fi
if [[ ! "$START_INDEX" =~ ^[0-9]+$ || ! "$END_INDEX" =~ ^[0-9]+$ ]]; then
  echo "START_INDEX and END_INDEX must be integers." >&2
  exit 1
fi
if [[ ! "$TRANSFER_WORKERS" =~ ^[1-9][0-9]*$ || "$TRANSFER_WORKERS" -gt 16 ]]; then
  echo "TRANSFER_WORKERS must be an integer between 1 and 16." >&2
  exit 1
fi
if [[ "$TRANSFER_METHOD" != "scp" && "$TRANSFER_METHOD" != "parallel-rsync" ]]; then
  echo "TRANSFER_METHOD must be scp or parallel-rsync." >&2
  exit 1
fi
if (( START_INDEX > END_INDEX || END_INDEX > 39 )); then
  echo "Expected 0 <= START_INDEX <= END_INDEX <= 39." >&2
  exit 1
fi

mkdir -p "$LOCAL_CHECKPOINTS" "$LOCAL_HF_ROOT" "$LOCAL_LOG_ROOT"

if ! ssh -S "$SSH_CONTROL_PATH" -O check "$REMOTE_HOST" >/dev/null 2>&1; then
  echo "Reusable SSH connection is unavailable at $SSH_CONTROL_PATH" >&2
  exit 1
fi
if ! python -c 'import torch; import olmo' >/dev/null 2>&1; then
  echo "Activate the molmoact2 Python environment before running this script." >&2
  exit 1
fi

TASKS=()
MODES=()
RUNS=()
CHECKPOINT_NAMES=()
STEPS=()

add_checkpoint() {
  TASKS+=("$1")
  MODES+=("$2")
  RUNS+=("$3")
  CHECKPOINT_NAMES+=("$4")
  STEPS+=("$5")
}

for step in 10000 20000 30000 50000 60000 70000 80000 90000; do
  add_checkpoint drawer full \
    "panda-drawer-ee-state-absolute-full-h30s30-bs32-2gpu-120k|panda-drawer-ee-state-absolute-full-h30s30-bs32-120k" \
    "step${step}" "$step"
  add_checkpoint cup full \
    "panda-stack-two-cup-ee-state-absolute-full-h30s30-bs32-2gpu-120k|panda-stack-two-cup-ee-state-absolute-full-h30s30-bs32-120k" \
    "step${step}" "$step"
done

for step in 10000 20000 30000 50000 60000 70000 80000; do
  add_checkpoint drawer lora \
    "panda-drawer-ee-state-absolute-lora-h30s30-bs32-120k" \
    "step${step}-merged" "$step"
  add_checkpoint cup lora \
    "panda-stack-two-cup-ee-state-absolute-lora-h30s30-bs32-120k" \
    "step${step}-merged" "$step"
done

for step in 10000 20000 30000 40000 50000 60000; do
  add_checkpoint sort full \
    "panda-sort-three-absolute-all-full-h30s30-bs64-4gpu-120k|panda-sort-three-absolute-all-full-h30s30-bs64-120k" \
    "step${step}" "$step"
done

for step in 10000 20000 30000 40000; do
  add_checkpoint sort lora \
    "panda-sort-three-absolute-all-lora-action-h30s30-bs64-120k" \
    "step${step}-merged" "$step"
done

if (( ${#TASKS[@]} != 40 )); then
  echo "Internal error: expected 40 conversions, found ${#TASKS[@]}." >&2
  exit 1
fi

resolve_remote_source() {
  local index="$1"
  local run
  local candidates
  IFS='|' read -r -a candidates <<< "${RUNS[$index]}"
  for run in "${candidates[@]}"; do
    for suffix in "-milestones" ""; do
      candidate="$REMOTE_CHECKPOINTS/${run}${suffix}/${CHECKPOINT_NAMES[$index]}"
      if ssh -S "$SSH_CONTROL_PATH" "$REMOTE_HOST" "test -d '$candidate'"; then
        RESOLVED_REMOTE_SOURCE="$candidate"
        RESOLVED_RUN="${run}${suffix}"
        return 0
      fi
    done
  done
  return 1
}

copy_checkpoint_parallel() {
  local remote_source="$1"
  local local_source="$2"
  local manifest_dir="$LOCAL_BASE/manifests"
  local manifest="$manifest_dir/files.txt"
  local manifest_prefix="$manifest_dir/worker-"
  local manifest_part
  local transfer_status=0
  local -a transfer_pids=()

  mkdir -p "$manifest_dir" "$local_source"
  rm -f -- "$manifest" "${manifest_prefix}"*

  ssh -S "$SSH_CONTROL_PATH" "$REMOTE_HOST" \
    "cd '$remote_source' && find . -type f -printf '%P\n'" > "$manifest"
  if [[ ! -s "$manifest" ]]; then
    echo "No source files found at $remote_source" >&2
    return 1
  fi

  split -n "r/$TRANSFER_WORKERS" -d -a 2 "$manifest" "$manifest_prefix"
  echo "Copying with $TRANSFER_WORKERS parallel file streams..."
  for manifest_part in "${manifest_prefix}"*; do
    [[ -s "$manifest_part" ]] || continue
    rsync -aPr --relative --partial --append-verify \
      --files-from="$manifest_part" \
      -e "ssh -S $SSH_CONTROL_PATH" \
      "$REMOTE_HOST:$remote_source/" \
      "$local_source/" &
    transfer_pids+=("$!")
  done

  for pid in "${transfer_pids[@]}"; do
    if ! wait "$pid"; then
      transfer_status=1
    fi
  done
  if (( transfer_status != 0 )); then
    echo "At least one checkpoint transfer stream failed." >&2
    return 1
  fi
}

copy_checkpoint_scp() {
  local remote_source="$1"
  local local_source="$2"
  local local_parent
  local_parent="$(dirname "$local_source")"
  mkdir -p "$local_parent"
  scp -o ControlPath="$SSH_CONTROL_PATH" -r \
    "$REMOTE_HOST:$remote_source" \
    "$local_parent/"
}

for (( index=START_INDEX; index<=END_INDEX; index++ )); do
  task="${TASKS[$index]}"
  mode="${MODES[$index]}"
  step="${STEPS[$index]}"
  checkpoint_name="${CHECKPOINT_NAMES[$index]}"
  relative_output="$task/$mode/step$step"
  remote_output="$REMOTE_HF_ROOT/$relative_output"

  echo
  echo "Processing $((index + 1))/40: $relative_output"

  if ssh -S "$SSH_CONTROL_PATH" "$REMOTE_HOST" \
    "test -f '$remote_output/config.json' && test -f '$remote_output/processor_config.json' && test -f '$remote_output/conversion_complete.json'"; then
    echo "Already complete on KIT, skipping."
    continue
  fi

  if ! resolve_remote_source "$index"; then
    echo "Source checkpoint is missing for index $index ($relative_output)." >&2
    exit 1
  fi

  local_source="$LOCAL_CHECKPOINTS/$RESOLVED_RUN/$checkpoint_name"
  local_output="$LOCAL_HF_ROOT/$relative_output"
  log_file="$LOCAL_LOG_ROOT/${task}-${mode}-step${step}.log"

  mkdir -p "$local_source" "$(dirname "$local_output")"

  echo "Copying source checkpoint from KIT with $TRANSFER_METHOD..."
  if [[ "$TRANSFER_METHOD" == "scp" ]]; then
    copy_checkpoint_scp "$RESOLVED_REMOTE_SOURCE" "$local_source"
  else
    copy_checkpoint_parallel "$RESOLVED_REMOTE_SOURCE" "$local_source"
  fi

  if [[ -e "$local_output" ]]; then
    incomplete="${local_output}.incomplete-$(date +%Y%m%d-%H%M%S)"
    echo "Preserving previous incomplete output at $incomplete"
    mv "$local_output" "$incomplete"
  fi

  echo "Converting with the low-memory loader..."
  /usr/bin/time -v \
    python -m olmo.hf_model.convert_molmoact2_to_hf \
      "$local_source" \
      "$local_output" \
      --attn_implementation sdpa \
      --max_shard_size 5GB \
      --low_memory \
      2>&1 | tee -a "$log_file"

  cat > "$local_output/conversion_complete.json" <<EOF
{
  "index": $index,
  "task": "$task",
  "mode": "$mode",
  "step": $step,
  "source_checkpoint": "$RESOLVED_REMOTE_SOURCE",
  "output_directory": "$remote_output",
  "conversion_mode": "low_memory"
}
EOF

  echo "Copying the HF checkpoint back to KIT..."
  ssh -S "$SSH_CONTROL_PATH" "$REMOTE_HOST" "mkdir -p '$remote_output' '$REMOTE_LOG_ROOT'"
  rsync -aP --partial \
    -e "ssh -S $SSH_CONTROL_PATH" \
    "$local_output/" \
    "$REMOTE_HOST:$remote_output/"
  rsync -aP --partial \
    -e "ssh -S $SSH_CONTROL_PATH" \
    "$log_file" \
    "$REMOTE_HOST:$REMOTE_LOG_ROOT/"

  if ! ssh -S "$SSH_CONTROL_PATH" "$REMOTE_HOST" \
    "test -f '$remote_output/config.json' && test -f '$remote_output/processor_config.json' && test -f '$remote_output/conversion_complete.json'"; then
    echo "Remote verification failed; temporary local files were retained." >&2
    exit 1
  fi

  case "$local_source" in
    "$LOCAL_CHECKPOINTS"/*) rm -rf -- "$local_source" ;;
    *) echo "Refusing to clean unexpected source path: $local_source" >&2; exit 1 ;;
  esac
  case "$local_output" in
    "$LOCAL_HF_ROOT"/*) rm -rf -- "$local_output" ;;
    *) echo "Refusing to clean unexpected output path: $local_output" >&2; exit 1 ;;
  esac
  echo "Verified on KIT; temporary local source and output were removed."
done

echo
echo "Requested conversion range is complete."
