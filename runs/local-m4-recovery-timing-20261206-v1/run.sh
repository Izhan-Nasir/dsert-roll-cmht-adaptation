#!/usr/bin/env bash
set -euo pipefail
r=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
cd "$r/../.."
source runs/local-detector-build-v2/environment.sh
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1 TF_CPP_MIN_LOG_LEVEL=3
(cd "$HOME/dsert-build/private-M3-sealed-v1-W6eREP" && sha256sum -c SHA256SUMS) > "$r/m3-verification.log"
timeout --kill-after=5s 295 /usr/bin/time -v -o "$r/resources.log" "$LEGACY_ENV/bin/python" -u "$r/timing.py" > "$r/execution.log" 2>&1
