#!/usr/bin/env bash
set -Eeuo pipefail
export EVIDENCE
EVIDENCE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$EVIDENCE/environment.sh"
revision=158d3e1dce94ce804405ffbc2291351231431541
export RUN_ROOT="$BUILD_ROOT/detector-v2"
mkdir "$RUN_ROOT"
stage=preflight
trap 'rc=$?; printf "FAILED stage=%s exit=%s line=%s\n" "$stage" "$rc" "$LINENO"; exit "$rc"' ERR
run() {
    printf '+ '; printf '%q ' "$@"; printf '\n'
    "$@"
}
begin() {
    stage=$1
    printf '\nSTAGE %s %s\n' "$stage" "$(date -Iseconds)"
}
df -B1 "$BUILD_ROOT" /tmp /mnt/c
free -b
[[ $(df -B1 --output=avail /mnt/c | tail -1) -ge 35000000000 ]]
[[ $(df -B1 --output=avail "$BUILD_ROOT" | tail -1) -ge 35000000000 ]]
[[ $(awk '/^MemAvailable:/ { print $2 }' /proc/meminfo) -ge 12582912 ]]
run nvidia-smi
for name in BUILD_ROOT LEGACY_ENV CUDA_HOME DETECTOR_SOURCE CC CXX PATH LD_LIBRARY_PATH CPATH LDFLAGS MAX_JOBS TORCH_CUDA_ARCH_LIST FORCE_CUDA PYTHONNOUSERSITE; do
    printf '%s=%q\n' "$name" "${!name}"
done
python -V
python -m pip --version
"$CXX" -dumpfullversion
nvcc --version
[[ $(git -C "$BUILD_ROOT/source" rev-parse HEAD) == "$revision" ]]
[[ -z $(git -C "$BUILD_ROOT/source" status --porcelain) ]]
python -m pip freeze --all > "$EVIDENCE/packages-before.txt"
python -m pip list --format=freeze > "$EVIDENCE/installed-constraints.txt"
run git clone --no-hardlinks --no-checkout "$BUILD_ROOT/source" "$DETECTOR_SOURCE"
run git -C "$DETECTOR_SOURCE" checkout --detach "$revision"
git -C "$DETECTOR_SOURCE" rev-parse HEAD | tee "$EVIDENCE/upstream-revision.txt"

begin vision-dependencies
wheel=mmcv_full-1.4.0-cp36-cp36m-manylinux1_x86_64.whl
run curl --fail --show-error --silent --location --max-time 180 -o "$RUN_ROOT/$wheel" "https://download.openmmlab.com/mmcv/dist/cu111/torch1.10.0/$wheel"
sha256sum "$RUN_ROOT/$wheel" "$BUILD_ROOT"/wheels/scatter-v3/*.whl | tee "$EVIDENCE/wheel-checksums.txt"
run python -m pip --disable-pip-version-check install --verbose \
    -c "$EVIDENCE/installed-constraints.txt" -c "$BUILD_ROOT/legacy-constraints.txt" \
    'timm<0.6' 'Cython==0.29.33' matplotlib terminaltables "$RUN_ROOT/$wheel"
run python -m pip check

begin verify-develop-dependencies
run python "$EVIDENCE/check-develop-deps.py" "$DETECTOR_SOURCE"
develop_home="$RUN_ROOT/develop-home"
mkdir "$develop_home"
printf '[develop]\nno-deps=1\n' > "$develop_home/.pydistutils.cfg"
run env HOME="$develop_home" python -c 'from setuptools import Distribution; d=Distribution(); d.parse_config_files(); assert d.get_finalized_command("develop").no_deps'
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
