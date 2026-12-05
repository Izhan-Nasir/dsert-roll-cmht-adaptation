export BUILD_ROOT="$HOME/dsert-build"
export LEGACY_ENV="$BUILD_ROOT/env"
export CUDA_HOME="$BUILD_ROOT/cuda-11.1"
export DETECTOR_SOURCE="$BUILD_ROOT/detector-v2-source"
export CC="$LEGACY_ENV/bin/x86_64-conda-linux-gnu-cc"
export CXX="$LEGACY_ENV/bin/x86_64-conda-linux-gnu-c++"
export PATH="$LEGACY_ENV/bin:$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:$LEGACY_ENV/lib:${LD_LIBRARY_PATH:-}"
export CPATH="$LEGACY_ENV/include${CPATH:+:$CPATH}"
export MAX_JOBS=2 PIP_NO_CACHE_DIR=1 TORCH_CUDA_ARCH_LIST=8.6 FORCE_CUDA=1
export PYTHONNOUSERSITE=1
detector_sysroot=$(realpath "$("$CXX" -print-sysroot)")
export LDFLAGS="${LDFLAGS:+$LDFLAGS }-Wl,--sysroot=$detector_sysroot"
