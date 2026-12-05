#!/usr/bin/env bash
set -euo pipefail
evidence=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$evidence/environment.sh"
cd "$RUN_ROOT"
printf '\nSTAGE final-package-inventory %s\n' "$(date -Iseconds)"
python -m pip freeze --all > "$evidence/packages-after.txt"
LC_ALL=C comm -13 <(LC_ALL=C sort "$evidence/packages-before.txt") <(LC_ALL=C sort "$evidence/packages-after.txt") > "$evidence/packages-added.txt"
LC_ALL=C comm -23 <(LC_ALL=C sort "$evidence/packages-before.txt") <(LC_ALL=C sort "$evidence/packages-after.txt") > "$evidence/packages-removed.txt"
[[ ! -s "$evidence/packages-removed.txt" ]]
"$HOME/miniconda3/bin/conda" list --prefix "$LEGACY_ENV" --explicit > "$evidence/conda-explicit.txt"
find "$LEGACY_ENV/lib/python3.6/site-packages" -maxdepth 1 -name '*.egg-link' -print -exec cat {} \; > "$evidence/editable-paths.txt"
set +e
python -m pip check > "$evidence/pip-check.log" 2>&1
pip_status=$?
set -e
cat "$evidence/pip-check.log"
[[ "$pip_status" -eq 1 ]]
[[ $(wc -l < "$evidence/pip-check.log") -eq 1 ]]
grep -iEx 'al3d[-_]det 0\.1\.0\+158d3e1 requires spconv, which is not installed\.' "$evidence/pip-check.log" >/dev/null
printf 'Only the approved spconv distribution-name mismatch was reported.\n'
printf '\nSTAGE operator-verification %s\n' "$(date -Iseconds)"
bash "$evidence/verify-all.sh" 2>&1 | tee "$evidence/operators.log"
printf '\nSTAGE archive %s\n' "$(date -Iseconds)"
archive="$RUN_ROOT/dsert-detector-env-cuda111-sm86.tar.gz"
test ! -e "$archive"
bundle="$RUN_ROOT/build-record"
mkdir "$bundle"
cp "$evidence"/{environment.sh,build.sh,launch.sh,launch-resume.sh,resume-after-preflight.sh,check-develop-deps.py,complete.sh,restore.sh,verify-all.sh,cuda-probe.py,waymo-probe.py,upstream-revision.txt,packages-after.txt,conda-explicit.txt,editable-paths.txt,wheel-checksums.txt,pip-check.log,generated-source.diff,operators.log,build.log} "$bundle"
cp "$evidence/build-resume.log" "$bundle/build-resume-through-verification.log"
find "$DETECTOR_SOURCE" -name build.ninja -print -exec cat {} \; > "$bundle/ninja-flags.txt"
cp "$bundle/ninja-flags.txt" "$evidence/ninja-flags.txt"
tar --sort=name --numeric-owner -C "$BUILD_ROOT" -cf - env cuda-11.1 detector-v2-source -C "$RUN_ROOT" build-record \
    | gzip -n -1 > "$archive"
stat --printf 'Archive: %n\nSize: %s bytes\n' "$archive" | tee "$evidence/archive-size.txt"
sha256sum "$archive" | tee "$evidence/archive-sha256.txt"
printf '\nSTAGE archive-restore %s\n' "$(date -Iseconds)"
mkdir "$RUN_ROOT/restore"
tar -xzf "$archive" -C "$RUN_ROOT/restore"
tar --list --verbose --numeric-owner -zf "$archive" > "$RUN_ROOT/archive-members.txt"
sha256sum "$RUN_ROOT/archive-members.txt" | tee "$evidence/archive-members-sha256.txt"
wc -l "$RUN_ROOT/archive-members.txt" | tee "$evidence/archive-member-count.txt"
export RUN_ROOT
unshare -Urm --propagation private bash "$evidence/restore.sh" 2>&1 | tee "$evidence/restore-verification.log"
for path in "$LEGACY_ENV" "$CUDA_HOME" "$DETECTOR_SOURCE"; do
    [[ $(stat -c '%d:%i' "$path") != $(stat -c '%d:%i' "$RUN_ROOT/restore/${path##*/}") ]]
done
printf 'Archive restoration: PASS; original paths are visible again outside the namespace.\n'
