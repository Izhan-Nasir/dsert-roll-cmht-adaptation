#!/usr/bin/env bash
set -uo pipefail
evidence=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
monitor() {
    printf 'timestamp,mem_total_KiB,mem_available_KiB,gpu_used_MiB,wsl_free_bytes,windows_free_bytes\n'
    while :; do
        ram=$(awk '/^MemTotal:/{t=$2} /^MemAvailable:/{print t "," $2}' /proc/meminfo)
        gpu=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
        disk=$(df -B1 --output=avail "$HOME/dsert-build" | tail -1 | tr -d ' ')
        physical=$(df -B1 --output=avail /mnt/c | tail -1 | tr -d ' ')
        printf '%s,%s,%s,%s,%s\n' "$(date -Iseconds)" "$ram" "$gpu" "$disk" "$physical"
        sleep 5
    done
}
monitor > "$evidence/resources-resume.csv" &
observer=$!
trap 'kill "$observer" 2>/dev/null || true; wait "$observer" 2>/dev/null || true' EXIT
time timeout --kill-after=15s 5365 bash "$evidence/resume-after-preflight.sh"
code=$?
printf 'DETECTOR BUILD EXIT CODE: %s\n' "$code"
exit "$code"
