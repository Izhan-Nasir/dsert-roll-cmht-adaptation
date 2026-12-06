#!/usr/bin/env bash
set -euo pipefail
run=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
cd "$run/../.."
root="$HOME/dsert-build"
source_dir="$root/private-M4-recovery-final-20261206-v1"
control="$root/private-M4-recovery-control-20261206-v1"
sealed="$root/private-M4-recovery-seal-20261206-v1"
[[ $(cat "$control/exit-code.txt") == 0 ]]
test -f "$source_dir/leave-one-unit.json"
sha256sum -c "$run/implementation.sha256"
source runs/local-detector-build-v2/environment.sh
"$LEGACY_ENV/bin/python" "$run/report.py" "$source_dir" "$root/private-M3-sealed-v1-W6eREP" "$control/report"
"$LEGACY_ENV/bin/python" "$run/verify-results.py" "$source_dir" "$root/private-M3-sealed-v1-W6eREP" "$control/report" > "$run/result-verification.log"
install -m 600 "$control/report/results.json" "$control/report/primary.csv" "$control/report/tables.md" "$run/"
cp -r "$control/report/figures" "$run/figures"
cp "$control/host-before.log" "$control/execution.log" "$control/exit-code.txt" "$run/"
mkdir -m 700 "$sealed"
mkdir "$sealed/raw" "$sealed/report" "$sealed/code"
cp "$source_dir"/{points.json,intervals.json,replicate-values.json,leave-one-unit.json} "$sealed/raw/"
cp -r "$control/report/." "$sealed/report/"
cp "$run"/{approval.json,input-identities.json,implementation.sha256,command.txt,limitations.md,result-verification.log,host-before.log,execution.log,exit-code.txt} "$sealed/"
cp "$run"/{report.py,verify-inputs.py,verify-results.py,seal.sh} "$sealed/code/"
cp runs/local-m4-heldout-20261206-v1/recovery.py runs/local-m4-recovery-timing-20261206-v1/run-full.sh    runs/local-m3-20261206-v1/{score,bootstrap}.py "$sealed/code/"
cp runs/local-m4-recovery-timing-20261206-v1/adjudication.md "$sealed/proposal-audit-adjudication.md"
printf '%s\n' '{"status":"PASS","predictions":17992,"fits":8,"replicates_per_width":1000,"seed":2026,"block_widths":[50,100,200],"gpu_forwards":0,"training_updates":0,"baseline_full_reruns":0}' > "$sealed/complete.json"
(
    cd "$sealed"
    find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS
    chmod -R a-w .
)
bash -c 'cd "$1" && sha256sum -c SHA256SUMS' bash "$sealed" > "$run/fresh-seal-verification.log"
sha256sum "$sealed/SHA256SUMS" > "$run/recovery-seal.sha256"
