#!/bin/bash
#SBATCH --job-name=prepare-panda-sort-three-continued
#SBATCH --account=ka
#SBATCH --partition=cpu_il
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=/dev/null
#SBATCH --error=/dev/null

set -euo pipefail

SOURCE="$HOME/molmoact2/datasets/panda_sort_three_continued_ee_fullres_full_v30"
OUTPUT="$HOME/molmoact2/datasets/panda_sort_three_continued_ee_state_absolute_molmoact2_v3"
LOG_DIR="$HOME/molmoact2/logs/dataset-preparation"

mkdir -p "$LOG_DIR"
exec > >(tee -a "$LOG_DIR/${SLURM_JOB_NAME}-${SLURM_JOB_ID}.out") \
  2> >(tee -a "$LOG_DIR/${SLURM_JOB_NAME}-${SLURM_JOB_ID}.err" >&2)

cd "$HOME/molmoact2/experiments"
source "$HOME/molmoact2/.venv_molmoact312/bin/activate"

if [[ ! -d "$SOURCE" ]]; then
  echo "Source dataset not found: $SOURCE" >&2
  exit 1
fi
if [[ -e "$OUTPUT" ]]; then
  echo "Output already exists; refusing to overwrite: $OUTPUT" >&2
  exit 1
fi

python scripts/prepare_panda_drawer_ee_state_dataset.py \
  --source "$SOURCE" \
  --variant absolute \
  --output "$OUTPUT" \
  --symlink-videos

echo "Prepared sorting dataset: $OUTPUT"
