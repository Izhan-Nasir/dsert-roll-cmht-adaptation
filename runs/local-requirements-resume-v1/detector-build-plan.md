# Proposed local detector build

## Requirements completed

The install command is in [install.sh](install.sh). It used the existing
protobuf constraint, pinned every preinstalled distribution to its current
version, and omitted torch_scatter from an evidence-directory copy of the
requirements. The original upstream file stayed byte-identical. Pip exited
0 in 1m26.559s after building pycocotools 2.0.7 and SharedArray 3.2.4 from
source. The pip log records their wheel checksums. The 35 additions and
empty removal list are in packages-added.txt and packages-removed.txt.
Matplotlib 3.3.4 came in with pycocotools. Both OpenCV distributions are
explicitly requested by upstream and share the cv2 module namespace.

## Procedure for approval

1. Capture versions, constraints, free space, memory, driver, compiler
   sysroot, installed distributions, and clean upstream status. Stage an
   independent local Git checkout at the same commit, with its own Git
   metadata. Run the original commands in that checkout. The setup
   scripts generate tracked version.py files and editable build artifacts.
   Record the generated version-file diff in the staged checkout.
2. Resolve timm<0.6, Cython==0.29.33 and terminaltables with a constrained
   pip transaction. Reuse matplotlib 3.3.4. Stage and hash the notebook's
   exact mmcv-full 1.4.0 cp36 Linux wheel from the OpenMMLab CUDA 11.1 /
   Torch 1.10.0 index. A WSL HEAD request returned 200 and 58,003,846 bytes.
   Require that the wheel installs for the existing Python and that
   mmcv.ops reports the intended compiler/CUDA build and runs CUDA NMS.
3. Preserve the verified v3 CC, CXX, CPATH, PATH, LD_LIBRARY_PATH and
   linker sysroot settings. Limit builds to MAX_JOBS=2 and sm_86. PyTorch
   reports the old libstdc++ ABI. Use its BuildExtension to supply the ABI
   macro and verify the effective compiler and linker flags in the log.
   Deformable attention requires a visible CUDA device as well as CUDA_HOME.
   Ninja is present. CMake is absent on PATH, and there are no
   CMakeLists.txt files in the pinned checkout or CMake invocations in
   these setup scripts.
4. Run the original Swin python setup.py develop, then bash setup_py.sh.
   Swin's vendored mmdet has no ext_modules in its setup and declares
   build/runtime dependencies. setup_py.sh registers al3d_utils (six CUDA
   extensions), al3d_det (editable Python), and
   MultiScaleDeformableAttention (a CUDA extension). Stop on the first
   fatal error, retain the complete command and log, and isolate the error
   in a short probe before proposing any additional compatibility change.
5. Before the develop commands, preinstall and check declared dependencies
   against the reviewed inventory. Propose using a temporary HOME with
   a .pydistutils.cfg containing [develop] and no-deps=1 for the original
   commands, then checking the resulting environment explicitly. Installed
   setuptools recognizes this option. al3d_det declares spconv, while the
   provided CUDA build is distributed as spconv-cu111 and supplies the
   actual spconv import. pkg_resources confirms the identifier mismatch.
   Default develop can try to fetch an additional spconv distribution.
   No source or metadata patch is proposed. Expect pip check to report
   this declaration after al3d_det registration. Record the raw output
   and fail acceptance for any other missing/conflicting dependency; require
   both the spconv import and an actual spconv CUDA operation.
6. Run tiny synthetic CUDA fixtures and synchronize after each. Cover
   MMCV NMS, spconv submanifold convolution, al3d_utils IoU/NMS,
   ROI-aware and ROI-point pooling, batch and stacked PointNet2 grouping
   or sampling, DCN, and the multi-scale deformable-attention forward and
   backward against the bundled reference. Assert expected results and
   finite gradients as applicable. Import the pinned Waymo TF operator in
   a separate process with GPU visibility disabled and run a tiny perfect
   box-match fixture. Its ELF dependency includes libtensorflow_framework.so.2.
   TensorFlow 2.0's loader may request older CUDA libraries, so preserve the
   actual runtime log and diagnose any hard failure before changing packages.
7. Archive the environment, CUDA toolkit, and staged checkout including
   editable targets and compiled artifacts, with version, file, and
   checksum manifests. Keep the archive outside Git. Extract it to new
   scratch space. Restore-test the same absolute paths in a private WSL
   user/mount namespace by binding the extracted trees over those paths
   for the verification subprocess only. A disposable ext4 bind marker
   passed and was invisible outside the namespace. The complete restore
   remains untested. Verify actual import paths and rerun the same
   synthetic operators from the restore. Keep archive and restore logs.

## Resource estimate

Measured after requirements: 7.51 GB environment, 5.70 GB toolkit, and
8.15 MB upstream checkout by apparent size. WSL reported about 16.0 GB
available RAM and 4.3 GB swap. The WSL filesystem reported about 759 GB
free and Windows C: about 118 GB free. Budget 35 GB of additional
storage for build intermediates, archive and extracted copy, allowing an
uncompressed envelope of roughly 13.2 GB per environment/toolkit copy.
Budget 8–12 GiB CPU RAM with two compiler jobs and under 2 GiB VRAM for
serial synthetic fixtures. These are estimates, not measured detector
peaks. The observed single-package scatter build took 5m11s. Plan for
45–75 minutes total and request a 90-minute wall-clock ceiling,
including build, operator verification, archive and restore. Measure stage
elapsed time and memory and record any timeout or partial results.
