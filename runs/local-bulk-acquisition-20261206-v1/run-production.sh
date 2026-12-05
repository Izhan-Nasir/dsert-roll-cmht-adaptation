#!/usr/bin/env bash
set -euo pipefail
r=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
cd "$r/../.."
source runs/local-detector-build-v2/environment.sh
export PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=1024 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
umask 077

mode=${1:?Specify S5, SE, SER or CMHT}
depth=${2:-2}
root="$HOME/dsert-build/private-production-v1"
args=(--mode "$mode" --prefetch "$depth" --output "$root/$mode")
if [[ ${3:-} != --execute-after-approval ]]; then
    exec "$LEGACY_ENV/bin/python" "$r/production.py" "${args[@]}"
fi
case "$mode" in
    S5|SE|SER) ceiling=180 ;;
    CMHT) ceiling=3600 ;;
    *) exit 2 ;;
esac
mkdir -p "$root/monitor"
receipt=$(mktemp -d "$root/monitor/${mode}.XXXXXX")
printf '%q ' "$0" "$@" > "$receipt/command.txt"
printf '\n' >> "$receipt/command.txt"
free -b > "$receipt/preflight.txt"
nvidia-smi --query-gpu=timestamp,name,memory.total,memory.used,memory.free --format=csv >> "$receipt/preflight.txt"
nvidia-smi --query-gpu=timestamp,utilization.gpu,utilization.memory,memory.total,memory.used \
  --format=csv,noheader,nounits --loop-ms=100 > "$receipt/gpu.csv" &
observer=$!
trap 'kill "$observer" 2>/dev/null || true; wait "$observer" 2>/dev/null || true' EXIT
set +e
timeout --kill-after=5s "$((ceiling-5))" /usr/bin/time -v -o "$receipt/resources.log" \
    "$LEGACY_ENV/bin/python" -u "$r/production.py" "${args[@]}" --execute > "$receipt/production.log" 2>&1
result=$?
set -e
printf '%s\n' "$result" > "$receipt/exit-code.txt"
exit "$result"
