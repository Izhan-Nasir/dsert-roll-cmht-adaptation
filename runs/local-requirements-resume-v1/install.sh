#!/usr/bin/env bash
set -euo pipefail
evidence=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export BUILD_ROOT="$HOME/dsert-build"
export LEGACY_ENV="$BUILD_ROOT/env"
export CUDA_HOME="$BUILD_ROOT/cuda-11.1"
export CC="$LEGACY_ENV/bin/x86_64-conda-linux-gnu-cc"
export CXX="$LEGACY_ENV/bin/x86_64-conda-linux-gnu-c++"
export PATH="$LEGACY_ENV/bin:$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:$LEGACY_ENV/lib:${LD_LIBRARY_PATH:-}"
export CPATH="$LEGACY_ENV/include${CPATH:+:$CPATH}"
export MAX_JOBS=2 PIP_NO_CACHE_DIR=1 TORCH_CUDA_ARCH_LIST=8.6 FORCE_CUDA=1
scatter_sysroot=$(realpath "$("$CXX" -print-sysroot)")
export LDFLAGS="${LDFLAGS:+$LDFLAGS }-Wl,--sysroot=$scatter_sysroot"
source_dir="$BUILD_ROOT/source"
revision=$(git -C "$source_dir" rev-parse HEAD)
printf 'Upstream: %s\n' "$revision"
[[ "$revision" == 158d3e1dce94ce804405ffbc2291351231431541 ]]
[[ -z "$(git -C "$source_dir" status --porcelain)" ]]
command -v python nvcc
python -V
python -m pip --version
"$CC" -dumpfullversion
"$CXX" -dumpfullversion
nvcc --version
ls "$LEGACY_ENV/conda-meta" | grep -E '^(libxcrypt|kernel-headers_linux-64|sysroot_linux-64)-'
df -B1 "$BUILD_ROOT" /tmp
free -b
nvidia-smi --query-gpu=name,driver_version,compute_cap,memory.total --format=csv
python -m pip freeze --all > "$evidence/packages-before.txt"
python -m pip list --format=freeze > "$evidence/installed-constraints.txt"
cp "$source_dir/requirements.txt" "$evidence/original-requirements.txt"
cp "$BUILD_ROOT/legacy-constraints.txt" "$evidence/protobuf-constraint.txt"
sha256sum "$evidence/original-requirements.txt" "$evidence/protobuf-constraint.txt" "$evidence/installed-constraints.txt"
grep -viE '^[[:space:]]*torch_scatter[[:space:]]*$' "$evidence/original-requirements.txt" > "$evidence/requirements-resume.txt"
python - <<'PY'
import torch, torchvision, torch_scatter, google.protobuf
print(torch.__version__, torchvision.__version__, torch_scatter.__version__, google.protobuf.__version__)
assert (torch.__version__, torchvision.__version__, torch_scatter.__version__, google.protobuf.__version__) == ("1.10.0+cu111", "0.11.0+cu111", "2.0.9", "3.19.6")
assert torch.version.cuda == "11.1" and torch.cuda.get_device_capability(0) == (8, 6)
PY
set +e
time timeout --kill-after=15s 585 python -m pip --disable-pip-version-check install --verbose \
  -c "$evidence/protobuf-constraint.txt" -c "$evidence/installed-constraints.txt" \
  -r "$evidence/requirements-resume.txt"
result=$?
set -e
echo "REQUIREMENTS INSTALL EXIT CODE: $result"
python -m pip freeze --all > "$evidence/packages-after.txt"
exit "$result"
