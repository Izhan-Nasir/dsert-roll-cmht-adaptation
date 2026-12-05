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
unset LDSHARED LDFLAGS CFLAGS CPPFLAGS
scratch=$(mktemp -d "$BUILD_ROOT/scatter-link-probe.XXXXXX")
cd "$scratch"
sha256sum "$BUILD_ROOT/wheels/torch_scatter-2.0.9.tar.gz"
command -v python nvcc
python -V
python -m pip --version
"$CC" -dumpfullversion
"$CXX" -dumpfullversion
nvcc --version
sysroot=$("$CXX" -print-sysroot)
echo "Compiler sysroot: $sysroot"
cat "$sysroot/usr/lib64/libpthread.so"
ls -lL "$sysroot/lib64/libpthread.so.0" "$sysroot/usr/lib64/libpthread_nonshared.a"
DISTUTILS_DEBUG=1 python -u - <<'PY'
import os
import subprocess
from pathlib import Path
import torch
from setuptools import setup
from distutils.ccompiler import new_compiler
from distutils.errors import LinkError
from distutils.sysconfig import customize_compiler

print("PyTorch:", torch.__version__, "CUDA:", torch.version.cuda)
print("GPU:", torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))
assert torch.__version__ == "1.10.0+cu111" and torch.version.cuda == "11.1"
assert torch.cuda.get_device_capability(0) == (8, 6)
Path("probe.cpp").write_text('#include <pthread.h>\nextern "C" pthread_t probe() { return pthread_self(); }\n')
prefix = Path(os.environ["LEGACY_ENV"])
torch_lib = Path(torch.__file__).parent / "lib"
cuda_lib = Path(os.environ["CUDA_HOME"]) / "lib64"
libraries = ["c10", "torch", "torch_cpu", "torch_python", "cudart", "c10_cuda", "torch_cuda_cu", "torch_cuda_cpp"]

def link(name, libs=()):
    compiler = new_compiler()
    customize_compiler(compiler)
    print(name, "configured linker:", " ".join(compiler.linker_so))
    compiler.link_shared_object(["probe.o"], name + ".so", libraries=list(libs),
                                library_dirs=[str(torch_lib), str(cuda_lib)], target_lang="c++")

subprocess.check_call([os.environ["CXX"], "-fPIC", "-c", "probe.cpp", "-o", "probe.o"])
try:
    link("original")
except LinkError as exc:
    print("Original link reproduced:", exc)
else:
    raise RuntimeError("Original link unexpectedly passed")

sysroot = subprocess.check_output([os.environ["CXX"], "-print-sysroot"], universal_newlines=True).strip()
os.environ["LDFLAGS"] = "-Wl,--sysroot=" + os.path.realpath(sysroot)
link("repaired")
link("repaired_torch_cuda", libraries)
subprocess.check_call(["readelf", "-d", "repaired_torch_cuda.so"])
import ctypes
ctypes.CDLL(os.path.abspath("repaired_torch_cuda.so"))
print("LINK AND LOAD PROBES: PASS")
PY
