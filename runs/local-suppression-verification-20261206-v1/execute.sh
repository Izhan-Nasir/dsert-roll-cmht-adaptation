#!/usr/bin/env bash
set -euo pipefail
r=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
cd "$r/../.."
source runs/local-detector-build-v2/environment.sh
export PYTHONHASHSEED=1024 PYTHONDONTWRITEBYTECODE=1
umask 077
export suppression_evidence="$r" suppression_private="$HOME/dsert-build/private-source-smoke-20261206-v1"
git rev-parse HEAD
git -C "$DETECTOR_SOURCE" rev-parse HEAD
free -b
nvidia-smi --query-gpu=name,memory.total,memory.used,memory.free --format=csv
nvidia-smi --query-gpu=timestamp,utilization.gpu,utilization.memory,memory.total,memory.used --format=csv,noheader,nounits --loop-ms=150 > "$r/gpu${SUPPRESSION_SUFFIX:-}.csv" &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true; wait "$monitor" 2>/dev/null || true' EXIT
set +e
timeout --kill-after=10s "${SUPPRESSION_TIMEOUT:-590}" bash -ex -c '
for state in "$@"; do
    /usr/bin/time -v -o "$suppression_evidence/$state${SUPPRESSION_SUFFIX:-}-process.log" \
      "$LEGACY_ENV/bin/python" -u "$suppression_evidence/verify.py" "$state" \
      "$suppression_private/suppression-v1-$state${SUPPRESSION_SUFFIX:-}" \
      > "$suppression_evidence/$state${SUPPRESSION_SUFFIX:-}.log" 2>&1
done
' bash "$@"
status=$?
set -e
echo "$status" > "$r/exit-code${SUPPRESSION_SUFFIX:-}.txt"
exit "$status"
