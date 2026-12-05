#!/usr/bin/env bash
set -euo pipefail
r=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
cd "$r/../.."
source runs/local-detector-build-v2/environment.sh
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
private="$HOME/dsert-build/private-cmht-geometry-20261206-v1"
# Explicit positional drive, frame, and unique results directory after future approval.
drive=$1
frame=$2
out=$3
test ! -e "$out"
free -b
nvidia-smi --query-gpu=name,memory.total,memory.used,memory.free --format=csv
nvidia-smi --query-gpu=timestamp,utilization.gpu,utilization.memory,memory.used --format=csv,noheader,nounits \
  --loop-ms=150 > "$out.gpu.csv" &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true; wait "$monitor" 2>/dev/null || true' EXIT
/usr/bin/time -v -o "$out.resources.log" timeout --kill-after=10s 290 "$LEGACY_ENV/bin/python" -u \
 scripts/cmht_target_smoke.py --converted "$private/verified-products/converted" \
 --drive "$drive" --frame "$frame" --execute-forward --output "$out"
