#!/usr/bin/env bash
set -euo pipefail
r=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
cd "$r/../.."
source runs/local-detector-build-v2/environment.sh
export PYTHONHASHSEED=1024 PYTHONDONTWRITEBYTECODE=1
umask 077
private="$HOME/dsert-build/private-source-smoke-20261206-v1"
printf '%s  %s\n' 17f82f6db0bf2244946e19911a8214833e750bd45762bfaa0ac750a760fee4d6 "$private/forward-v1/private-outputs.npz" | sha256sum -c
git rev-parse HEAD
git -C "$DETECTOR_SOURCE" rev-parse HEAD
git -C "$DETECTOR_SOURCE" diff --name-only
for route in baseline overlay; do
    test ! -e "$private/parity-v1-corrected-$route"
done
free -b
nvidia-smi --query-gpu=name,driver_version,memory.total,memory.used,memory.free --format=csv
monitor() {
    echo 'timestamp,mem_available_kib,gpu_used_mib'
    while :; do
        printf '%s,%s,%s\n' "$(date -Iseconds)" "$(awk '/^MemAvailable:/{print $2}' /proc/meminfo)" \
            "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)"
        sleep 0.25
    done
}
monitor > "$r/resources-corrected.csv" &
observer=$!
trap 'kill "$observer" 2>/dev/null || true; wait "$observer" 2>/dev/null || true' EXIT
export parity_evidence="$r" parity_private="$private"
set +e
timeout --kill-after=10s 250 bash -ex -c '
for route in baseline overlay; do
    /usr/bin/time -v -o "$parity_evidence/$route-corrected-process.log" \
        "$LEGACY_ENV/bin/python" -u "$parity_evidence/parity-run.py" "$route" "$parity_private/parity-v1-corrected-$route" \
        > "$parity_evidence/$route-corrected.log" 2>&1
done
'
status=$?
set -e
echo "$status" > "$r/exit-code-corrected.txt"
exit "$status"
