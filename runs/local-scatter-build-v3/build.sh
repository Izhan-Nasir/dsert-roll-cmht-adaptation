#!/usr/bin/env bash
set -euo pipefail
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
archive="$BUILD_ROOT/wheels/torch_scatter-2.0.9.tar.gz"
wheel_dir="$BUILD_ROOT/wheels/scatter-v3"
printf '%s  %s\n' 08f5511d64473badf0a71d156b36dc2b09b9c2f00a7cd373b935b490c477a7f1 "$archive" | sha256sum -c
mkdir "$wheel_dir"
"$LEGACY_ENV/bin/python" -m pip freeze --all > "$wheel_dir/packages-before.txt"
set +e
time timeout --kill-after=30s 1800 "$LEGACY_ENV/bin/python" -m pip \
  --disable-pip-version-check wheel --verbose --no-index --no-deps \
  --no-build-isolation --wheel-dir "$wheel_dir" "$archive"
result=$?
echo "SCATTER BUILD V3 EXIT CODE: $result"
exit "$result"
