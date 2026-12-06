#!/usr/bin/env bash
set -euo pipefail
r=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
cd "$r/../.."
source runs/local-detector-build-v2/environment.sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED=1024
umask 077
out="$HOME/dsert-build/private-M4-heldout-20261206-v1"
mkdir "$out"
(cd "$HOME/dsert-build/private-M3-sealed-v1-W6eREP" && sha256sum -c SHA256SUMS) > "$r/m3-seal-verification.log"
CUDA_VISIBLE_DEVICES='' "$LEGACY_ENV/bin/python" "$r/preflight.py" > "$r/checkpoint-preflight.json"
free -b > "$out/host-preflight.log"
nvidia-smi > "$out/gpu-preflight.log"
nvidia-smi --query-gpu=timestamp,utilization.gpu,utilization.memory,memory.used,memory.total,temperature.gpu \
 --format=csv,noheader,nounits --loop-ms=1000 > "$out/gpu.csv" &
g=$!
vmstat -w -t 2 > "$out/host.log" &
h=$!
trap 'kill "$g" "$h" 2>/dev/null || true; wait "$g" "$h" 2>/dev/null || true' EXIT
timeout --kill-after=10s 5990 bash -e -c '
for method in A3 A4; do
 for drive in dusk_clear_0 night_rain_0 night_rain_1 night_rain_2; do
    label="$method-$drive"
    /usr/bin/time -v -o "$3/$label-resources.log" "$1" -u "$2/execute-model.py" --execute \
       --method "$method" --drive "$drive" --output "$3/$label" --approval "$2/approval.json" \
       > "$3/$label.log" 2>&1
 done
done
' heldout "$LEGACY_ENV/bin/python" "$r" "$out"
