#!/usr/bin/env bash
set -euo pipefail
[[ $# == 2 ]] || { echo 'Usage: run-gpu-diagnostic.sh APPROVAL_JSON NEW_PRIVATE_OUTPUT' >&2; exit 2; }
approval=$(realpath "$1")
output=$(realpath -m "$2")
[[ ! -e "$output" ]]
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
source runs/local-detector-build-v2/environment.sh
export LEGACY_ENV
timeout --kill-after=5s 295 bash -eu -c '
    "$LEGACY_ENV/bin/python" -u runs/local-a5-cpu-audit-20261207-v1/gpu_diagnostic.py --approval "$1" --output "$2"
    "$LEGACY_ENV/bin/python" -u runs/local-a5-cpu-audit-20261207-v1/gpu_diagnostic.py --approval "$1" --output "$2" --restore-only
' bash "$approval" "$output"
