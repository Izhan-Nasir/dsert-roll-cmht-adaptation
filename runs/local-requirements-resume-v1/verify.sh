#!/usr/bin/env bash
set -uo pipefail
build="$HOME/dsert-build"
export PATH="$build/env/bin:$build/cuda-11.1/bin:$PATH"
export LD_LIBRARY_PATH="$build/cuda-11.1/lib64:$build/env/lib:${LD_LIBRARY_PATH:-}"
scratch=$(mktemp -d)
failure=0
python - "$scratch" <<'PY' || failure=1
import sys
import uuid
from pathlib import Path

import numpy as np
from pycocotools import mask
import SharedArray as sa
from google import protobuf
from tensorboardX import SummaryWriter
from tensorboardX.proto.event_pb2 import Event
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

scratch = Path(sys.argv[1])
pixels = np.asfortranarray(np.array([[0, 1], [1, 0]], dtype=np.uint8))
assert np.array_equal(mask.decode(mask.encode(pixels)), pixels)
print("pycocotools native mask round trip: PASS")

name = "shm://dsert_verify_" + uuid.uuid4().hex
array = sa.create(name, (2,), dtype=np.float32)
try:
    array[:] = [1, 2]
    assert sa.attach(name).tolist() == [1, 2]
finally:
    sa.delete(name)
print("SharedArray native create/attach: PASS")

assert protobuf.__version__ == "3.19.6"
assert Event.FromString(Event(step=2).SerializeToString()).step == 2
with SummaryWriter(str(scratch)) as writer:
    writer.add_scalar("probe", 3.0, 2)
accumulator = EventAccumulator(str(scratch)).Reload()
scalar, = accumulator.Scalars("probe")
assert (scalar.step, scalar.value) == (2, 3.0)
print("tensorboardX / protobuf event write/read: PASS")
PY
python -m pip check || failure=1
python -u - <<'PY' || failure=1
import torch
import torch_scatter

assert torch.__version__ == "1.10.0+cu111"
assert torch.version.cuda == "11.1"
assert torch_scatter.__version__ == "2.0.9"

for device in ("cpu", "cuda"):
    values = torch.tensor([1., 2.], device=device)
    index = torch.tensor([0, 0], device=device)
    total = torch_scatter.scatter_add(values, index)
    maximum, argmax = torch_scatter.scatter_max(values, index)
    if device == "cuda":
        torch.cuda.synchronize()
    assert (total.item(), maximum.item(), argmax.item()) == (3.0, 2.0, 1)
    print(device, "scatter_add:", total.item(), "native scatter_max:", maximum.item(), "index:", argmax.item())

assert torch.cuda.is_available()
assert torch.cuda.get_device_capability(0) == (8, 6)
assert torch.ones(1, device="cuda").item() == 1.0
print("PyTorch CUDA smoke: PASS on", torch.cuda.get_device_name(0))
PY
exit "$failure"
