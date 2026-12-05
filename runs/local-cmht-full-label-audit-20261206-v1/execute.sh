#!/usr/bin/env bash
set -euo pipefail
r=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
cd "$r/../.."
source runs/local-detector-build-v2/environment.sh
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=-1
umask 077
export LABEL_INDEX="$HOME/dsert-build/private-cmht-index-20261206-v1"
export LABEL_DEST="$HOME/dsert-build/private-cmht-label-audit-v1"
export LABEL_MANIFEST="$HOME/dsert-build/private-cmht-geometry-20261206-v1"
export LABEL_EVIDENCE="$r"
test ! -e "$LABEL_DEST"
df -B1 "$HOME/dsert-build" /mnt/d
test "$(df -B1 --output=avail "$HOME/dsert-build" | tail -1)" -ge 64000000
test "$(df -B1 --output=avail /mnt/d | tail -1)" -ge 64000000
python - <<'PY'
import json, os
from pathlib import Path
index=Path(os.environ["LABEL_INDEX"])
plan=json.loads((index/"recommended-label-plan.json").read_text())
receipt=json.loads(Path("runs/local-cmht-index-20261206-v1/index-receipt.jsonl").read_text().splitlines()[-1])
assert plan["already_transferred_index_bytes"]==receipt["index_body_bytes"]==8623327
groups=[g for s in plan["drives"].values() for g in s["ranges"]]
assert len(groups)==20 and sum(len(x["members"]) for x in groups)==8996
assert all(not x["gap_bytes"] and 0<x["stop"]-x["start"]<=1048576 for x in groups)
assert sum(x["stop"]-x["start"] for x in groups)==3691619
print("Verified response-body plan: 8623327 prior + 3691619 future = 12314946 cumulative bytes")
PY
# No retry. The outer timeout bounds acquisition and analysis together.
set +e
/usr/bin/time -v -o "$r/combined-resources.log" timeout --kill-after=5s 115 bash -ex -c '
"$LEGACY_ENV/bin/python" -u scripts/cmht_label_extract.py \
 "$LABEL_INDEX/recommended-label-plan.json" "$LABEL_INDEX" "$LABEL_DEST" --approved-body-cap 16000000
"$LEGACY_ENV/bin/python" -u scripts/cmht_label_orientation_audit.py \
 "$LABEL_MANIFEST" "$LABEL_DEST" "$LABEL_DEST/audit.json"
'
status=$?
set -e
echo "$status" > "$r/exit-code.txt"
exit "$status"
