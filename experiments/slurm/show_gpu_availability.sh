#!/bin/bash
set -euo pipefail

PARTITIONS="${GPU_PARTITIONS:-gpu_h100,gpu_h100_il,gpu_h100_short,dev_gpu_h100,gpu_a100_il,gpu_a100_short}"

echo "GPU partition summary"
sinfo -p "$PARTITIONS" -o '%20P %8a %12l %8D %8t %20G %N'
echo
echo "GPU nodes"
sinfo -N -p "$PARTITIONS" -o '%18N %20P %10T %20G %8c %10m'
echo
echo "Your queued/running jobs"
squeue -u "$USER" -o '%.18i %.28j %.10T %.18P %.10M %.30R'
