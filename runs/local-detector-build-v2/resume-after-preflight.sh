#!/usr/bin/env bash
set -Eeuo pipefail
export EVIDENCE
EVIDENCE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$EVIDENCE/environment.sh"
export RUN_ROOT="$BUILD_ROOT/detector-v2"
stage=verify-develop-override
trap 'rc=$?; printf "FAILED stage=%s exit=%s line=%s\n" "$stage" "$rc" "$LINENO"; exit "$rc"' ERR
run() {
    printf '+ '; printf '%q ' "$@"; printf '\n'
    "$@"
}
begin() {
    stage=$1
    printf '\nSTAGE %s %s\n' "$stage" "$(date -Iseconds)"
}
develop_home="$RUN_ROOT/develop-home"
run env HOME="$develop_home" python -c 'from setuptools import Distribution; d=Distribution(); d.parse_config_files(); cmd=d.get_command_obj("develop"); cmd.ensure_finalized(); print("develop no_deps:", cmd.no_deps); assert cmd.no_deps'
begin swin
cd "$DETECTOR_SOURCE/detection/al3d_det/models/image_modules/swin_model"
run env HOME="$develop_home" python setup.py develop
begin setup_py
cd "$DETECTOR_SOURCE"
run env HOME="$develop_home" bash setup_py.sh
git status --short > "$EVIDENCE/staged-checkout-status.txt"
git diff --no-ext-diff > "$EVIDENCE/generated-source.diff"
begin native-verification-and-archive
run bash "$EVIDENCE/complete.sh"
printf 'ALL DETECTOR STAGES: PASS\n'
