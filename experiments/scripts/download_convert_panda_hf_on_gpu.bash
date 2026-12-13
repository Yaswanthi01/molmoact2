#!/usr/bin/env bash

set -Eeuo pipefail

REMOTE_HOST="${REMOTE_HOST:-ka_ugqju@uc3-login2.scc.kit.edu}"
REMOTE_WORKSPACE="${REMOTE_WORKSPACE:-/pfs/work9/workspace/scratch/ka_ugqju-molmoact2-checkpoints}"
REMOTE_CHECKPOINTS="$REMOTE_WORKSPACE/checkpoints"
SSH_CONTROL_PATH="${SSH_CONTROL_PATH:-/tmp/molmoact2-login2-${USER}.sock}"

SOURCE_CACHE="${SOURCE_CACHE:-/tmp/molmoact2-hf-source-$USER}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$HOME/molmoact2-hf-checkpoints}"
LOG_ROOT="${LOG_ROOT:-$OUTPUT_ROOT/logs}"
START_INDEX="${START_INDEX:-0}"
END_INDEX="${END_INDEX:-39}"

if [[ "$SOURCE_CACHE" != /tmp/* ]]; then
  echo "SOURCE_CACHE must be a dedicated directory below /tmp: $SOURCE_CACHE" >&2
  exit 1
fi
if [[ "$OUTPUT_ROOT" != /* ]]; then
  echo "OUTPUT_ROOT must be an absolute path: $OUTPUT_ROOT" >&2
  exit 1
fi
if [[ ! "$START_INDEX" =~ ^[0-9]+$ || ! "$END_INDEX" =~ ^[0-9]+$ ]]; then
  echo "START_INDEX and END_INDEX must be integers." >&2
  exit 1
fi
if (( START_INDEX > END_INDEX || END_INDEX > 39 )); then
  echo "Expected 0 <= START_INDEX <= END_INDEX <= 39." >&2
  exit 1
fi

mkdir -p "$SOURCE_CACHE" "$OUTPUT_ROOT" "$LOG_ROOT"

if ! ssh -S "$SSH_CONTROL_PATH" -O check "$REMOTE_HOST" >/dev/null 2>&1; then
  echo "Reusable KIT SSH connection is unavailable: $SSH_CONTROL_PATH" >&2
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
  echo "Internal error: expected 40 checkpoints, found ${#TASKS[@]}." >&2
  exit 1
fi

resolve_remote_source() {
  local index="$1"
  local run
  local suffix
  local candidate
  local -a candidates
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

output_is_complete() {
  local output_dir="$1"
  [[ -s "$output_dir/config.json" ]] || return 1
  [[ -s "$output_dir/processor_config.json" ]] || return 1
  [[ -s "$output_dir/conversion_complete.json" ]] || return 1
  python - "$output_dir" <<'PY'
import json
import pathlib
import sys

root = pathlib.Path(sys.argv[1])
single = root / "model.safetensors"
index = root / "model.safetensors.index.json"
if single.is_file() and single.stat().st_size > 0:
    raise SystemExit(0)
if not index.is_file():
    raise SystemExit(1)
payload = json.loads(index.read_text())
shards = set(payload.get("weight_map", {}).values())
if not shards:
    raise SystemExit(1)
raise SystemExit(0 if all((root / shard).is_file() and (root / shard).stat().st_size > 0 for shard in shards) else 1)
PY
}

missing_count=0
completed_count=0

for (( index=START_INDEX; index<=END_INDEX; index++ )); do
  task="${TASKS[$index]}"
  mode="${MODES[$index]}"
  step="${STEPS[$index]}"
  checkpoint_name="${CHECKPOINT_NAMES[$index]}"
  relative_output="$task/$mode/step$step"
  output_dir="$OUTPUT_ROOT/$relative_output"
  log_file="$LOG_ROOT/${task}-${mode}-step${step}.log"

  echo
  echo "Processing $((index + 1))/40: $relative_output"

  if output_is_complete "$output_dir"; then
    echo "Already complete locally, skipping."
    completed_count=$((completed_count + 1))
    continue
  fi

  if ! resolve_remote_source "$index"; then
    echo "MISSING: $relative_output" | tee -a "$LOG_ROOT/missing.log"
    missing_count=$((missing_count + 1))
    continue
  fi

  local_source="$SOURCE_CACHE/$RESOLVED_RUN/$checkpoint_name"
  local_parent="$(dirname "$local_source")"
  mkdir -p "$local_parent" "$(dirname "$output_dir")"

  echo "Downloading source checkpoint with scp..."
  scp -o ControlPath="$SSH_CONTROL_PATH" -r \
    "$REMOTE_HOST:$RESOLVED_REMOTE_SOURCE" \
    "$local_parent/"

  if [[ -e "$output_dir" ]]; then
    incomplete="${output_dir}.incomplete-$(date +%Y%m%d-%H%M%S)"
    echo "Preserving incomplete output at $incomplete"
    mv "$output_dir" "$incomplete"
  fi

  echo "Converting with the low-memory loader..."
  /usr/bin/time -v \
    python -m olmo.hf_model.convert_molmoact2_to_hf \
      "$local_source" \
      "$output_dir" \
      --attn_implementation sdpa \
      --max_shard_size 5GB \
      --low_memory \
      2>&1 | tee -a "$log_file"

  cat > "$output_dir/conversion_complete.json" <<EOF
{
  "index": $index,
  "task": "$task",
  "mode": "$mode",
  "step": $step,
  "source_checkpoint": "$RESOLVED_REMOTE_SOURCE",
  "output_directory": "$output_dir",
  "conversion_mode": "low_memory"
}
EOF

  if ! output_is_complete "$output_dir"; then
    echo "Local HF verification failed; temporary source was retained." >&2
    exit 1
  fi

  case "$local_source" in
    "$SOURCE_CACHE"/*) rm -rf -- "$local_source" ;;
    *) echo "Refusing to clean unexpected source path: $local_source" >&2; exit 1 ;;
  esac
  completed_count=$((completed_count + 1))
  echo "Verified locally and removed the temporary raw checkpoint."
done

echo
echo "Requested range finished."
echo "Completed or already present: $completed_count"
echo "Missing sources: $missing_count"
echo "HF output root: $OUTPUT_ROOT"
