#!/usr/bin/env bash
set -euo pipefail
if [[ $# != 2 ]]; then
    echo 'Usage: run-full.sh APPROVAL_JSON NEW_PRIVATE_OUTPUT_DIRECTORY' >&2
    exit 2
fi
approval=$(realpath "$1")
output=$(realpath -m "$2")
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
source runs/local-detector-build-v2/environment.sh
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1 TF_CPP_MIN_LOG_LEVEL=3
export LEGACY_ENV
timeout --kill-after=5s 3595 bash -eu -c '
    (cd "$HOME/dsert-build/private-M3-sealed-v1-W6eREP" && sha256sum -c SHA256SUMS)
    exec /usr/bin/time -v "$LEGACY_ENV/bin/python" runs/local-m4-heldout-20261206-v1/recovery.py --approval "$1" --output "$2"
' bash "$approval" "$output"
