# Local torch_scatter 2.0.9 source build v2

The existing v2 log was present at inspection. No v2 build process was
active and the v2 wheel directory was empty. No full build was launched
during this review. The build log records pip failure and linker exit
status 1. It does not capture the enclosing pipeline's exit code.

The exact NVCC and G++ commands emitted by pip are in [build.log](build.log).
The previously failing CUDA translation unit, segment_csr_cuda.cu,
compiled for sm_86. The first fatal error occurred while linking
_segment_csr_cuda.so: GNU ld could not resolve /lib64/libpthread.so.0
and /usr/lib64/libpthread_nonshared.a.

The verified source archive SHA-256 was
08f5511d64473badf0a71d156b36dc2b09b9c2f00a7cd373b935b490c477a7f1.
The pinned upstream checkout was clean at
158d3e1dce94ce804405ffbc2291351231431541.

## Root cause and smallest verified repair

Python 3.6's distutils LDSHARED includes -Wl,--sysroot=/.
The compiler selects the isolated glibc 2.17 libpthread.so linker
script, but ld resolves its absolute GROUP entries against the WSL
root with that flag. Both files exist in the Conda compiler sysroot.

Run `bash runs/local-scatter-build-v2/link-probe.sh` from the research
repository to reproduce the failure with one C++ object. The probe
then appends the explicit compiler sysroot via LDFLAGS and repeats
the link. The fixed probe linked and loaded with the same PyTorch and
CUDA libraries listed in the failing command. See [link-probe.log](link-probe.log).

For the next approved build, use the existing compiler and CUDA
environment, set the following only in the build subprocess, and
direct the output to a new scatter-v3 directory and log. Retain the
30-minute timeout and MAX_JOBS=2.

```bash
scatter_sysroot=$(realpath "$("$CXX" -print-sysroot)")
export LDFLAGS="${LDFLAGS:+$LDFLAGS }-Wl,--sysroot=$scatter_sysroot"
```

This changes link-time file resolution for the subprocess. The probe
did not change installed dependencies, package sources, system headers,
or the CUDA architecture. A full rebuild requires approval. Wheel
metadata, wheel installation, CPU and CUDA scatter, post-install
pip check and the PyTorch CUDA smoke test remain pending.
