#!/usr/bin/env bash
set -euo pipefail
evidence=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$evidence/environment.sh"
cd "$RUN_ROOT"
for suite in paths regressions vision utilities attention; do
    printf '\nCUDA suite: %s\n' "$suite"
    python -u "$evidence/cuda-probe.py" "$suite"
done
printf '\nWaymo CPU evaluator in a separate process\n'
env CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=1 TF_NUM_INTEROP_THREADS=1 TF_NUM_INTRAOP_THREADS=1 \
    python -u "$evidence/waymo-probe.py"
