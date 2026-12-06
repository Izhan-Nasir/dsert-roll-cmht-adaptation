#!/usr/bin/env bash
set -euo pipefail
run=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
cd "$run/../.."
source runs/local-detector-build-v2/environment.sh
approval=$(realpath "${1:?Provide the documented approval record}")
output=${2:?Provide a new private parent directory}
python="$LEGACY_ENV/bin/python"
"$python" - "$approval" "$output" <<'PY'
from pathlib import Path
import json
import sys
approval=json.loads(Path(sys.argv[1]).read_text())
assert approval.get('shared_stage_formally_confirmed') is True
assert approval.get('scope')=='one_m4_update_per_method'
assert Path.home()/'dsert-build' in Path(sys.argv[2]).resolve().parents
PY
umask 077
mkdir "$output"
free -b > "$output/preflight.log"
nvidia-smi >> "$output/preflight.log"
nvidia-smi --query-gpu=timestamp,utilization.gpu,utilization.memory,memory.used,memory.total \
 --format=csv,noheader,nounits --loop-ms=250 > "$output/gpu.csv" &
observer=$!
trap 'kill "$observer" 2>/dev/null || true; wait "$observer" 2>/dev/null || true' EXIT
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED=2026
timeout --kill-after=5s 295 bash -e -c '
for method in A3 A4; do
    /usr/bin/time -v -o "$3/$method-resources.log" "$1" -u "$2/feasibility.py" \
        --held night_rain_0 --method "$method" --approval "$4" --output "$3/$method" \
        > "$3/$method.log" 2>&1
    /usr/bin/time -v -o "$3/$method-restore-resources.log" "$1" -u "$2/restore-feasibility.py" \
        "$3/$method" > "$3/$method-restore.log" 2>&1
done
' smoke "$python" "$run" "$output" "$approval"
