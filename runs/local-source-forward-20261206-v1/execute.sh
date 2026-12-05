#!/usr/bin/env bash
set -euo pipefail
cd "/home/khanh/CV project/dsert-roll-cmht-adaptation"
r=runs/local-source-forward-20261206-v1
destination="$HOME/dsert-build/private-source-smoke-20261206-v1/forward-v1"
test ! -e "$destination"
source runs/local-detector-build-v2/environment.sh
[[ "$DETECTOR_SOURCE" == /home/khanh/dsert-build/detector-v2-source ]]
[[ "$(git -C "$DETECTOR_SOURCE" rev-parse HEAD)" == 158d3e1dce94ce804405ffbc2291351231431541 ]]
{
date -Iseconds
free -b
nvidia-smi --query-gpu=name,driver_version,memory.total,memory.used,memory.free --format=csv
git -C "$DETECTOR_SOURCE" rev-parse HEAD
"$LEGACY_ENV/bin/python" -V
"$CUDA_HOME/bin/nvcc" --version
} > "$r/baseline.log"
monitor() {
    echo "timestamp,mem_available_kib,gpu_memory_used_mib"
    while :; do
        printf '%s,%s,%s\n' "$(date -Iseconds)" "$(awk '/^MemAvailable:/{print $2}' /proc/meminfo)" \
            "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)"
        sleep 0.25
    done
}
monitor > "$r/resources.csv" &
observer=$!
trap 'kill "$observer" 2>/dev/null || true; wait "$observer" 2>/dev/null || true' EXIT
set +e
set -x
/usr/bin/time -v -o "$r/process-resources.log" timeout --kill-after=10s 290 \
  bash runs/local-source-smoke-input-20261206-v1/run-smoke.sh \
  --mode forward --output "$destination" > "$r/forward.log" 2>&1
code=$?
set +x
echo "$code" > "$r/exit-code.txt"
exit "$code"
