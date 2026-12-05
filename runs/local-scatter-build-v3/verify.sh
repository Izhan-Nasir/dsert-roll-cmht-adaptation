#!/usr/bin/env bash
set -euo pipefail
BUILD_ROOT="$HOME/dsert-build"
LEGACY_ENV="$BUILD_ROOT/env"
CUDA_HOME="$BUILD_ROOT/cuda-11.1"
export PATH="$LEGACY_ENV/bin:$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:$LEGACY_ENV/lib:${LD_LIBRARY_PATH:-}"
export PIP_NO_CACHE_DIR=1
wheel_dir="$BUILD_ROOT/wheels/scatter-v3"
shopt -s nullglob
wheels=("$wheel_dir"/torch_scatter-2.0.9-*.whl)
[[ ${#wheels[@]} -eq 1 ]]
wheel=${wheels[0]}
stat --printf 'Wheel: %n\nSize: %s bytes\n' "$wheel"
sha256sum "$wheel"
python -m pip --disable-pip-version-check install --no-index --no-deps "$wheel"
python -u - <<'PY'
import torch
import torch_scatter

print("PyTorch:", torch.__version__)
print("CUDA:", torch.version.cuda)
print("torch_scatter:", torch_scatter.__version__)
print("torch_scatter installed at:", torch_scatter.__file__)
assert torch.__version__ == "1.10.0+cu111"
assert torch.version.cuda == "11.1"
assert torch_scatter.__version__ == "2.0.9"

for device in ["cpu", "cuda"]:
    x = torch.tensor([1., 2.], device=device)
    i = torch.tensor([0, 0], device=device)
    y = torch_scatter.scatter_add(x, i)
    maximum, argmax = torch_scatter.scatter_max(x, i)
    if device == "cuda":
        torch.cuda.synchronize()
    print(device, "scatter result:", y.item())
    assert y.item() == 3.0
    print(device, "native scatter_max:", maximum.item(), "index:", argmax.item())
    assert (maximum.item(), argmax.item()) == (2.0, 1)

print("TORCH_SCATTER VERIFICATION: PASS")
PY
python -m pip check
python -u - <<'PY'
import torch

print("PyTorch:", torch.__version__)
print("CUDA:", torch.version.cuda)
assert torch.cuda.is_available()
print("GPU:", torch.cuda.get_device_name(0))
value = torch.ones(1, device="cuda").item()
print("CUDA tensor value:", value)
assert value == 1.0
print("PYTORCH CUDA SMOKE TEST: PASS")
PY
python -m pip freeze --all > "$wheel_dir/packages-after.txt"
diff -u "$wheel_dir/packages-before.txt" "$wheel_dir/packages-after.txt" || [[ $? -eq 1 ]]
