#!/usr/bin/env bash

set -Eeuo pipefail

export BUILD_ROOT="$HOME/dsert-build"
export LEGACY_ENV="$BUILD_ROOT/env"
export CUDA_HOME="$BUILD_ROOT/cuda-11.1"

export CC="$LEGACY_ENV/bin/x86_64-conda-linux-gnu-cc"
export CXX="$LEGACY_ENV/bin/x86_64-conda-linux-gnu-c++"

export PATH="$LEGACY_ENV/bin:$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:$LEGACY_ENV/lib:${LD_LIBRARY_PATH:-}"

export MAX_JOBS=2
export PIP_NO_CACHE_DIR=1

PYTHON="$LEGACY_ENV/bin/python"
REPO="$BUILD_ROOT/source"
REVISION="158d3e1dce94ce804405ffbc2291351231431541"

stage() {
    echo
    echo "================================================"
    echo "STAGE: $1"
    echo "TIME: $(date -Iseconds)"
    echo "================================================"
}

trap 'echo "BUILD FAILED at line $LINENO"' ERR

stage "Preflight"

test ! -e "$REPO"
test ! -e "$BUILD_ROOT/legacy-environment.tar.gz"

"$PYTHON" --version
"$CXX" --version
"$CUDA_HOME/bin/nvcc" --version

nvidia-smi

"$BUILD_ROOT/cuda-probe"

FREE_BYTES=$(df -B1 --output=avail /tmp | tail -1)

if (( FREE_BYTES < 24000000000 )); then
    echo "Insufficient temporary storage."
    exit 1
fi

stage "Fetch pinned upstream detector"

git init "$REPO"

git -C "$REPO" fetch --depth=1 \
    https://github.com/Chohoonhee/DSERT-RoLL-3DOD.git \
    "$REVISION"

git -C "$REPO" checkout --detach "$REVISION"

test "$(git -C "$REPO" rev-parse HEAD)" = "$REVISION"

cd "$REPO"

stage "Install PyTorch 1.10.0+cu111"

"$PYTHON" -m pip install \
    "https://download.pytorch.org/whl/cu111/torch-1.10.0%2Bcu111-cp36-cp36m-linux_x86_64.whl"

stage "Install torchvision 0.11.0+cu111"

"$PYTHON" -m pip install \
    "https://download.pytorch.org/whl/cu111/torchvision-0.11.0%2Bcu111-cp36-cp36m-linux_x86_64.whl"

stage "Verify PyTorch CUDA execution"

"$PYTHON" -c "
import torch
print('PyTorch:', torch.__version__)
print('CUDA:', torch.version.cuda)
assert torch.cuda.is_available()
print('GPU:', torch.cuda.get_device_name(0))
value = torch.ones(1, device='cuda').item()
assert value == 1.0
print('CUDA tensor:', value)
"

stage "Install sparse and metric packages"

"$PYTHON" -m pip install \
    "spconv-cu111==2.1.25" \
    "waymo-open-dataset-tf-2-0-0==1.3.1"

stage "Install original project requirements"

"$PYTHON" -m pip install \
    -r requirements.txt \
    -f "https://data.pyg.org/whl/torch-1.10.0+cu111.html"

stage "Install vision dependencies"

"$PYTHON" -m pip install \
    "timm<0.6" \
    "cython==0.29.33" \
    matplotlib \
    terminaltables \
    "https://download.openmmlab.com/mmcv/dist/cu111/torch1.10.0/mmcv_full-1.4.0-cp36-cp36m-manylinux1_x86_64.whl"

stage "Install Swin"

cd "$REPO/detection/al3d_det/models/image_modules/swin_model"

"$PYTHON" setup.py develop

stage "Compile detector extensions"

cd "$REPO"

bash setup_py.sh

stage "Load Waymo metric operators"

"$PYTHON" -c "
from waymo_open_dataset.metrics.ops import py_metrics_ops
print(py_metrics_ops.detection_metrics)
"

stage "Record installed packages"

"$PYTHON" -m pip freeze > "$BUILD_ROOT/packages.txt"

stage "Archive environment, source and toolkit"

cd "$BUILD_ROOT"

tar -czf legacy-environment.tar.gz.partial \
    env source cuda-11.1

mv legacy-environment.tar.gz.partial \
   legacy-environment.tar.gz

sha256sum legacy-environment.tar.gz

stage "BUILD COMPLETED"

echo "DETECTOR BUILD: COMPLETED"

