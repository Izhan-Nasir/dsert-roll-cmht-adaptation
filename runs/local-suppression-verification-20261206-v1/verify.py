"""One source-state forward with file, module, and fusion assertions."""
import argparse
import builtins
from contextlib import ExitStack
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import random
import sys
from unittest.mock import patch

repo = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(repo))
parity_path = repo / "runs/local-default-overlay-parity-20261206-v1/parity-run.py"
spec = importlib.util.spec_from_file_location("parity", str(parity_path))
parity = importlib.util.module_from_spec(spec)
spec.loader.exec_module(parity)
smoke, torch = parity.smoke, parity.torch
from overlays.dsert import Interventions, build
import cv2
import numpy as np


def input_view(private, out, switches):
    view = out / "input-view"
    sample = private / "sample"
    for source in sample.rglob("*"):
        if not source.is_file():
            continue
        parts = source.relative_to(sample).parts
        if (switches.suppress_event and {"rectified_EVENT_L", "VOXEL_L"}.intersection(parts)
                or switches.suppress_radar and "RADAR_Tilted" in parts):
            continue
        target = view.joinpath(*parts)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.symlink_to(source)
    return view


def record_open(func, api, access, view):
    def wrapped(path, *args, **kwargs):
        if isinstance(path, (str, Path)):
            try:
                relative = Path(path).relative_to(view)
            except ValueError:
                pass
            else:
                access.append(dict(api=api, path=str(relative)))
        return func(path, *args, **kwargs)
    return wrapped


def feature_summary(tensor):
    return dict(shape=list(tensor.shape), nonzero=int(torch.count_nonzero(tensor)),
                finite=bool(torch.isfinite(tensor).all()))


def audit_fusion(stack, fusion, event_off, trace):
    active = [None]
    projection = fusion.point_projector.forward

    def projector(*args, **kwargs):
        camera = kwargs["cam_key"]
        active[0] = camera
        trace.setdefault("projection", []).append(camera)
        return projection(*args, **kwargs)

    def attention(_, args):
        trace.setdefault("attention", []).append(active[0])

    def gate(_, args, output):
        camera_order = list(fusion.image_list)
        assert camera_order == ["camera_0", "camera_1", "camera_2"]
        assert args[0].shape[1] == output.shape[1] == 3
        trace["camera_order"] = camera_order
        trace["before_gate"] = {cam: feature_summary(args[0][:, index]) for index, cam in enumerate(camera_order)}
        trace["after_gate"] = {cam: feature_summary(output[:, index]) for index, cam in enumerate(camera_order)}
        for stage in ("before_gate", "after_gate"):
            assert all(record["finite"] for record in trace[stage].values())
        if event_off:
            assert all("camera_2" not in trace.get(key, []) for key in ("projection", "attention"))
            assert trace["before_gate"]["camera_2"]["nonzero"] == trace["after_gate"]["camera_2"]["nonzero"] == 0

    stack.enter_context(patch.object(fusion.point_projector, "forward", projector))
    stack.callback(fusion.fuse_blocks.register_forward_pre_hook(attention).remove)
    stack.callback(fusion.cam_attn.register_forward_hook(gate).remove)


def radar_audit(stack, lidar, trace, switched_off):
    fusion = lidar.lidar_radar_union
    def dense(_, args):
        half = lidar.backbone2d_radar.num_bev_features
        trace["dense_radar_channels"] = feature_summary(args[0][:, :half])
        if switched_off:
            assert trace["dense_radar_channels"]["nonzero"] == 0
    stack.callback(lidar.backbone2d_radar.fusion.register_forward_pre_hook(dense).remove)

    lidar_sites = {}
    keys = ["x_conv1", "x_conv2", "x_conv3", "x_conv4", "out"]
    def sparse_inputs(_, args):
        batch = args[0]
        ms = dict(batch["multi_scale_3d_features_radar"], out=batch["encoded_spconv_tensor_radar"])
        trace["sparse_radar_sites"] = {key: len(value.indices) for key, value in ms.items()}
        if switched_off:
            assert all(count == 0 for count in trace["sparse_radar_sites"].values())
            lidar_sites.update({key: value.indices for key, value in
                                dict(batch["multi_scale_3d_features"], out=batch["encoded_spconv_tensor"]).items()})
    def sparse_outputs(_, args, output):
        if switched_off:
            ms = dict(output["multi_scale_3d_features"], out=output["encoded_spconv_tensor"])
            trace["sparse_lidar_sites_preserved"] = {}
            for key, value in ms.items():
                before, after = lidar_sites[key], value.indices
                same = (before.shape == after.shape and torch.equal(
                    torch.unique(before, dim=0, sorted=True), torch.unique(after, dim=0, sorted=True)))
                trace["sparse_lidar_sites_preserved"][key] = same
                assert same, key
    def radar_slice(key):
        def check(_, args):
            x = args[0]
            record = feature_summary(x[:, x.shape[1] // 2:])
            trace.setdefault("sparse_radar_channels", {})[key] = record
            if switched_off:
                assert record["nonzero"] == 0, key
        return check
    stack.callback(fusion.register_forward_pre_hook(sparse_inputs).remove)
    stack.callback(fusion.register_forward_hook(sparse_outputs).remove)
    for key, projector in zip(keys, fusion.projector_list):
        stack.callback(projector.register_forward_pre_hook(radar_slice(key)).remove)


def density_fixture(model):
    fusion = model.lidar.roi_head.crossattention_pointhead
    width = fusion.pts_key_proj[0].in_features
    coords = torch.tensor([[0., 0., 0., 0.], [0., 1., 0., 0.]], device="cuda")
    points = torch.ones(2, width, device="cuda")
    cameras = ("camera_0", "camera_1")
    batch = {"image_shape": {key: torch.tensor([[2, 2]], device="cuda") for key in cameras},
             "image_features": {"layer1_feat2d": {key: [torch.ones(fusion.mid_channels, 2, 2, device="cuda")]
                                                  for key in cameras}}}
    def synthetic_projection(**kwargs):
        assert kwargs["cam_key"] in cameras
        grid = torch.tensor([[0, 0], [1, 1]], device="cuda")
        return dict(image_grid=[grid], batch_voxel=[coords], point_mask=[torch.ones(2, dtype=torch.bool, device="cuda")],
                    image_depths=[torch.ones(2, device="cuda")])
    trace = {}
    with ExitStack() as stack:
        stack.enter_context(patch.object(fusion.point_projector, "forward", synthetic_projection))
        audit_fusion(stack, fusion, True, trace)
        result = fusion(batch, points, coords, layer_name="layer1")
        trace["output"] = feature_summary(result)
        assert trace["output"]["finite"] and trace["attention"] == list(cameras)
    return trace


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("state", choices=("S5", "SE", "SER"))
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    private = Path.home() / "dsert-build/private-source-smoke-20261206-v1"
    out = args.out.resolve()
    assert private in out.parents
    out.mkdir(mode=0o700)
    switches = Interventions(args.state != "S5", args.state == "SER")
    view = input_view(private, out, switches)
    access = []
    torch.manual_seed(1024)
    random.seed(1024)
    logger = smoke.common_utils.create_logger(rank=0)
    with torch.no_grad():
        try:
            with patch.object(builtins, "open", record_open(builtins.open, "open", access, view)), \
                 patch.object(np, "load", record_open(np.load, "numpy.load", access, view)), \
                 patch.object(cv2, "imread", record_open(cv2.imread, "cv2.imread", access, view)):
                dataset, batch, receipt = smoke.prepare(
                    Path(os.environ["DETECTOR_SOURCE"]).resolve(), private,
                    repo / "runs/source-smoke-input/summary.json", logger, sample=view, interventions=switches)
        finally:
            smoke.write_receipt(out / "file-access.json", access)
        smoke.write_receipt(out / "inputs.json", receipt)
        with (out / "resolved-config.yaml").open("x") as f:
            smoke.yaml.safe_dump(json.loads(json.dumps(smoke.cfg, default=str)), f, sort_keys=False)
        paths = [item["path"] for item in access]
        assert any("/LIDAR_LIVOX_Tilted/" in p for p in paths)
        assert any("/rectified_crop_RGB_L/" in p for p in paths)
        assert any("/rectified_THERMAL_L/" in p for p in paths)
        assert any("/VOXEL_L/" in p for p in paths) == (not switches.suppress_event)
        assert any("/RADAR_Tilted/" in p for p in paths) == (not switches.suppress_radar)
        if switches.suppress_event:
            assert not any("/rectified_EVENT_L/" in p for p in paths)
        model = build(smoke.cfg.MODEL, len(smoke.cfg.CLASS_NAMES), dataset, switches)
        smoke.coverage(model, private / "checkpoint_epoch_20.pth", out)
        before = parity.digest(model.state_dict())
        execution, fusion, radar = {}, {}, {}
        def count(name):
            def hook(*_):
                execution[name] = execution.get(name, 0) + 1
            return hook
        with ExitStack() as stack:
            for name in ("img_backbone", "thermal_backbone", "event_backbone"):
                stack.callback(getattr(model.camera, name).register_forward_pre_hook(count(name)).remove)
            for name in ("vfe_radar", "backbone3d_radar", "map_to_bev_radar", "backbone2d_radar", "dense_head"):
                stack.callback(getattr(model.lidar, name).register_forward_pre_hook(count(name)).remove)
            audit_fusion(stack, model.lidar.roi_head.crossattention_head, switches.suppress_event, fusion)
            stack.callback(model.lidar.roi_head.crossattention_pointhead.register_forward_pre_hook(count("density_query")).remove)
            radar_audit(stack, model.lidar, radar, switches.suppress_radar)
            try:
                smoke.forward(model, batch, out)
            finally:
                smoke.write_receipt(out / "execution.json", dict(modules=execution, x_conv3=fusion, radar=radar))
        assert execution["img_backbone"] == execution["thermal_backbone"] == execution["dense_head"] == 1
        assert execution.get("event_backbone", 0) == (0 if switches.suppress_event else 1)
        for name in ("vfe_radar", "backbone3d_radar", "map_to_bev_radar", "backbone2d_radar"):
            assert execution.get(name, 0) == (0 if switches.suppress_radar else 1), name
        assert execution.get("density_query", 0) == 0 and "after_gate" in fusion
        if args.state == "SE":
            smoke.write_receipt(out / "density-fixture.json", density_fixture(model))
        after = parity.digest(model.state_dict())
        assert before == after
        smoke.write_receipt(out / "audit.json", dict(state=args.state, interventions=vars(switches),
                           seed=1024, torch_deterministic=torch.are_deterministic_algorithms_enabled(),
                           cudnn_deterministic=torch.backends.cudnn.deterministic, cudnn_benchmark=torch.backends.cudnn.benchmark,
                           state_before=before, state_after=after,
                           radar_points=int(batch["points_radar"].shape[0]), suppressed_radar_sentinels=0 if switches.suppress_radar else None))


if __name__ == "__main__":
    main()
