#!/usr/bin/env bash
set -euo pipefail
r=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
cd "$r/../.."
source runs/local-detector-build-v2/environment.sh
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED=1024
export target_evidence="$r" target_root="$HOME/dsert-build/private-cmht-geometry-20261206-v1"
umask 077
mkdir "$target_root/target-smoke-v1"
free -b
nvidia-smi --query-gpu=name,driver_version,memory.total,memory.used,memory.free --format=csv
git rev-parse HEAD
git -C "$DETECTOR_SOURCE" rev-parse HEAD
nvidia-smi --query-gpu=timestamp,utilization.gpu,utilization.memory,memory.total,memory.used --format=csv,noheader,nounits --loop-ms=150 > "$r/gpu.csv" &
pid=$!
trap 'kill "$pid" 2>/dev/null || true; wait "$pid" 2>/dev/null || true' EXIT
set +e
timeout --kill-after=10s 290 bash -ex -c '
for test in dusk_clear_0:90 night_rain_0:0 night_rain_1:0 night_rain_2:326; do
    drive=${test%:*}
    frame=${test#*:}
    date -Iseconds
    /usr/bin/time -v -o "$target_evidence/$drive-process.log" \
      "$LEGACY_ENV/bin/python" -u scripts/cmht_target_smoke.py --converted "$target_root/verified-products/converted" \
      --drive "$drive" --frame "$frame" --execute-forward --output "$target_root/target-smoke-v1/$drive" \
      > "$target_evidence/$drive.log" 2>&1
    date -Iseconds
done'
status=$?
set -e
echo "$status" > "$r/exit-code.txt"
exit "$status"
