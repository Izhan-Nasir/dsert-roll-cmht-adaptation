import importlib
import os
from pathlib import Path
import sys

import torch

cuda = torch.device("cuda")
prefix = Path(os.environ["LEGACY_ENV"]).resolve()
source = Path(os.environ["DETECTOR_SOURCE"]).resolve()


def equal(name, result, expected):
    if result.is_cuda:
        torch.cuda.synchronize()
    actual = result.detach().cpu()
    target = torch.as_tensor(expected, dtype=actual.dtype)
    print(name, "shape:", tuple(actual.shape), "expected:", target.tolist(), "actual:", actual.tolist())
    assert actual.shape == target.shape
    torch.testing.assert_close(actual, target, rtol=1e-5, atol=1e-6)


def regressions():
    import torch_scatter
    assert (torch.__version__, torch.version.cuda, torch_scatter.__version__) == ("1.10.0+cu111", "11.1", "2.0.9")
    assert torch.cuda.get_device_capability(0) == (8, 6)
    equal("PyTorch CUDA ones, shape (1,)", torch.ones(1, device=cuda), [1.])
    for device in ("cpu", "cuda"):
        x = torch.tensor([1., 2.], device=device)
        i = torch.tensor([0, 0], device=device)
        equal(device + " scatter_add input (2,)", torch_scatter.scatter_add(x, i), [3.])
        value, argmax = torch_scatter.scatter_max(x, i)
        equal(device + " scatter_max", value, [2.])
        equal(device + " scatter_max index", argmax, [1])


def vision():
    import mmcv
    import spconv.pytorch as spconv
    from mmcv.ops import get_compiler_version, get_compiling_cuda_version, nms
    from pkg_resources import get_distribution

    assert mmcv.__version__ == "1.4.0"
    assert get_distribution("spconv-cu111").version == "2.1.25"
    print("MMCV compiled with:", get_compiler_version(), get_compiling_cuda_version())
    boxes = torch.tensor([[0., 0., 2., 2.], [0., 0., 2., 2.]], device=cuda)
    scores = torch.tensor([0.9, 0.8], device=cuda)
    _, keep = nms(boxes, scores, 0.5)
    assert keep.is_cuda
    equal("MMCV CUDA NMS inputs (2,4) and (2,)", keep, [0])

    coords = torch.tensor([[0, 0, 0, 0], [0, 1, 1, 1]], device=cuda, dtype=torch.int32)
    features = torch.tensor([[1.], [2.]], device=cuda)
    sparse_input = spconv.SparseConvTensor(features, coords, [2, 2, 2], 1)
    with torch.no_grad():
        conv = spconv.SubMConv3d(1, 1, 1, bias=False).cuda()
        conv.weight.fill_(3.)
        output = conv(sparse_input)
    assert output.features.is_cuda
    equal("spconv CUDA sparse features input (2,1), coords (2,4)", output.features, [[3.], [6.]])
    equal("spconv coordinates", output.indices, coords.cpu())


def utilities():
    from al3d_utils.ops.dcn.deform_conv import DeformConv
    from al3d_utils.ops.iou3d_nms import iou3d_nms_utils as iou
    from al3d_utils.ops.pointnet2.pointnet2_batch import pointnet2_utils as batch
    from al3d_utils.ops.pointnet2.pointnet2_stack import pointnet2_utils as stack
    from al3d_utils.ops.roiaware_pool3d.roiaware_pool3d_utils import RoIAwarePool3d
    from al3d_utils.ops.roipoint_pool3d.roipoint_pool3d_utils import RoIPointPool3d

    box = torch.tensor([[0., 0., 0., 2., 2., 2., 0.]], device=cuda)
    pair = box.repeat(2, 1)
    equal("al3d CUDA IoU boxes (1,7)", iou.boxes_iou3d_gpu(box, box), [[1.]])
    keep, _ = iou.nms_gpu(pair, torch.tensor([0.9, 0.8], device=cuda), 0.5)
    equal("al3d CUDA NMS boxes (2,7)", keep, [0])
    point = torch.tensor([[0., 0., 0.]], device=cuda)
    feature = torch.tensor([[7.]], device=cuda)
    pooled = RoIAwarePool3d(1)(box, point, feature)
    equal("ROI-aware CUDA pool box (1,7), points (1,3), features (1,1)", pooled, [[[[[7.]]]]])
    pooled, empty = RoIPointPool3d(1, (0., 0., 0.))(point[None], feature[None], box[None])
    equal("ROI-point CUDA pool box (1,1,7), points (1,1,3), features (1,1,1)", pooled, [[[[0., 0., 0., 7.]]]])
    equal("ROI-point empty flag", empty, [[0]])

    points = torch.tensor([[[0., 0., 0.], [2., 0., 0.]]], device=cuda)
    equal("PointNet2 batch CUDA FPS input (1,2,3)", batch.furthest_point_sample(points, 2), [[0, 1]])
    count = torch.tensor([2], dtype=torch.int32, device=cuda)
    one = torch.tensor([1], dtype=torch.int32, device=cuda)
    idx, empty = stack.ball_query(0.5, 1, points[0], count, points[0, :1], one)
    equal("PointNet2 stack CUDA ball query inputs (2,3) and (1,3)", idx, [[0]])
    equal("PointNet2 stack empty flag", empty, [False])

    image = torch.arange(4, dtype=torch.float32, device=cuda).reshape(1, 1, 2, 2)
    offset = torch.zeros(1, 2, 2, 2, device=cuda)
    with torch.no_grad():
        conv = DeformConv(1, 1, 1).cuda()
        conv.weight.fill_(2.)
        output = conv(image, offset)
    equal("al3d DCN CUDA image (1,1,2,2), offset (1,2,2,2)", output, [[[[0., 2.], [4., 6.]]]])


def attention():
    from al3d_det.models.ops.functions.ms_deform_attn_func import (
        MSDeformAttnFunction, ms_deform_attn_core_pytorch,
    )
    value = torch.tensor([1., 2., 3., 4.], device=cuda).reshape(1, 4, 1, 1).requires_grad_()
    location = torch.tensor([0.5, 0.5], device=cuda).reshape(1, 1, 1, 1, 1, 2).requires_grad_()
    weight = torch.ones(1, 1, 1, 1, 1, device=cuda, requires_grad=True)
    shapes = torch.tensor([[2, 2]], device=cuda, dtype=torch.long)
    starts = torch.zeros(1, device=cuda, dtype=torch.long)
    inputs = (value, location, weight)
    print("MSDA input shapes:", [tuple(t.shape) for t in inputs])
    output = MSDeformAttnFunction.apply(value, shapes, starts, location, weight, 1)
    reference = ms_deform_attn_core_pytorch(value, shapes.cpu(), location, weight)
    equal("MSDA CUDA forward", output, [[[2.5]]])
    equal("MSDA PyTorch reference", reference, output.detach().cpu())
    gradients = torch.autograd.grad(output.sum(), inputs)
    expected = torch.autograd.grad(reference.sum(), inputs)
    for name, actual, target in zip(("value", "location", "weight"), gradients, expected):
        assert torch.isfinite(actual).all()
        equal("MSDA CUDA backward " + name, actual, target.cpu())


def verify_paths():
    import al3d_det
    import mmdet
    import MultiScaleDeformableAttention
    for name in ("torch", "torch_scatter", "mmcv._ext", "spconv",
                 "al3d_det", "mmdet", "MultiScaleDeformableAttention"):
        module = importlib.import_module(name)
        location = Path(module.__file__).resolve()
        print("Resolved", name, location)
        assert prefix in location.parents or source in location.parents
    if os.getenv("RESTORE_MODE") == "1":
        for root in (prefix, source, Path(os.environ["CUDA_HOME"])):
            matches = [line for line in Path("/proc/self/mountinfo").read_text().splitlines()
                       if line.split()[4] == str(root)]
            print("Restore mount:", matches)
            assert len(matches) == 1 and "/detector-v2/restore/" in matches[0].split()[3]


commands = dict(regressions=regressions, vision=vision, utilities=utilities, attention=attention, paths=verify_paths)
commands[sys.argv[1]]()
if os.getenv("RESTORE_MODE") == "1":
    live_checkout = str(Path(os.environ["BUILD_ROOT"]) / "source") + "/"
    mapped = {row.split(maxsplit=5)[-1] for row in Path("/proc/self/maps").read_text().splitlines()
              if len(row.split(maxsplit=5)) == 6 and row.split(maxsplit=5)[-1].startswith("/")}
    assert not any(path.startswith(live_checkout) for path in mapped)
    cuda_root = Path(os.environ["CUDA_HOME"]).resolve()
    libraries = [Path(path) for path in mapped
                 if any(token in Path(path).name for token in ("libtorch", "libcudart", "libc10"))]
    assert any("libtorch" in path.name for path in libraries)
    for path in sorted(libraries):
        print("Mapped restored library:", path)
        assert prefix in path.resolve().parents or cuda_root in path.resolve().parents
print(sys.argv[1], "PASS; Torch peak allocated bytes:", torch.cuda.max_memory_allocated())
