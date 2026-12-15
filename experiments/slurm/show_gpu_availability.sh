#!/bin/bash
set -euo pipefail

echo "Immediately idle cluster resources"
if command -v sinfo_t_idle >/dev/null 2>&1; then
  sinfo_t_idle
else
  echo "sinfo_t_idle is unavailable on this login node."
fi
echo
echo "Your queued/running jobs"
squeue -u "$USER" -o '%.18i %.28j %.10T %.18P %.10M %.30R'
echo
echo "Estimated start times for your pending jobs"
squeue --start -u "$USER" -o '%.18i %.28j %.10T %.18P %.20S %.30R' || true
