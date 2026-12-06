#!/usr/bin/env bash
set -euo pipefail
r=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
cd "$r/../.."
source runs/local-detector-build-v2/environment.sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED=2026
umask 077
output="$HOME/dsert-build/private-M4-production-20261206-v1"
mkdir "$output"
nvidia-smi > "$output/gpu-preflight.txt"
free -b > "$output/host-preflight.txt"
nvidia-smi --query-gpu=timestamp,utilization.gpu,utilization.memory,memory.used,memory.total,temperature.gpu \
  --format=csv,noheader,nounits --loop-ms=1000 > "$output/gpu.csv" &
gpu=$!
vmstat -w -t 2 > "$output/host.log" &
host=$!
trap 'kill "$gpu" "$host" 2>/dev/null || true; wait "$gpu" "$host" 2>/dev/null || true' EXIT
timeout --kill-after=10s 9110 bash -e -c '
for method in A3 A4; do
 for drive in night_rain_0 dusk_clear_0 night_rain_1 night_rain_2; do
    label="$method-$drive"
    M4_FIRST_FIT=0
    test "$label" != A3-night_rain_0 || M4_FIRST_FIT=1
    export M4_FIRST_FIT
    /usr/bin/time -v -o "$3/$label-resources.log" "$1" -u "$2/train.py" --held "$drive" \
        --method "$method" --output "$3/$label" > "$3/$label.log" 2>&1
    /usr/bin/time -v -o "$3/$label-restore-resources.log" "$1" -u "$2/train.py" --held "$drive" \
        --method "$method" --output "$3/$label" --restore-final > "$3/$label-restore.log" 2>&1
 done
done
' train "$LEGACY_ENV/bin/python" "$r" "$output"
