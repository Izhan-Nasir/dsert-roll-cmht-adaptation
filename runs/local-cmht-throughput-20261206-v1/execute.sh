#!/usr/bin/env bash
set -euo pipefail
r=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
cd "$r/../.."
source runs/local-detector-build-v2/environment.sh
export PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=1024 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export benchmark_evidence="$r" benchmark_private="$HOME/dsert-build/private-cmht-geometry-20261206-v1/throughput-v1"
umask 077
mkdir "$benchmark_private"
free -b
nvidia-smi --query-gpu=name,driver_version,memory.total,memory.used,memory.free --format=csv
git rev-parse HEAD
git -C "$DETECTOR_SOURCE" rev-parse HEAD
nvidia-smi --query-gpu=timestamp,utilization.gpu,utilization.memory,memory.total,memory.used \
  --format=csv,noheader,nounits --loop-ms=100 > "$r/gpu.csv" &
observer=$!
trap 'kill "$observer" 2>/dev/null || true; wait "$observer" 2>/dev/null || true' EXIT
set +e
timeout --kill-after=10s 290 bash -ex -c '
for depth in 0 2; do
    date -Iseconds
    /usr/bin/time -v -o "$benchmark_evidence/depth-$depth-process.log" \
      "$LEGACY_ENV/bin/python" -u scripts/cmht_persistent_benchmark.py \
      --execute --prefetch "$depth" --repeats 4 --output "$benchmark_private/depth-$depth" \
      > "$benchmark_evidence/depth-$depth.log" 2>&1
    date -Iseconds
done'
status=$?
set -e
echo "$status" > "$r/exit-code.txt"
exit "$status"
