"""Run one audited pass through the direct or default-overlay constructor."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import random
import sys
import time

repo = Path(__file__).resolve().parents[2]
smoke_path = repo / "runs/local-source-smoke-input-20261206-v1/smoke.py"
spec = importlib.util.spec_from_file_location("source_smoke", str(smoke_path))
smoke = importlib.util.module_from_spec(spec)
spec.loader.exec_module(smoke)
torch = smoke.torch


def digest(tensors):
    result = hashlib.sha256()
    for name, tensor in sorted(tensors.items()):
        array = tensor.detach().cpu().contiguous().numpy()
        result.update(json.dumps([name, str(array.dtype), array.shape]).encode() + b"\0")
        result.update(memoryview(array.reshape(-1)).cast("B"))
    return result.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("route", choices=("baseline", "overlay"))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    private = Path.home() / "dsert-build/private-source-smoke-20261206-v1"
    out = args.output.resolve()
    if private not in out.parents:
        raise ValueError("Output must be private")
    out.mkdir(mode=0o700)
    seed = 1024
    random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    cuda_determinism = getattr(torch, "are_deterministic_algorithms_enabled", lambda: None)
    logger = smoke.common_utils.create_logger(rank=0)
    with torch.no_grad():
        dataset, batch, inputs = smoke.prepare(Path(os.environ["DETECTOR_SOURCE"]).resolve(), private,
                                                repo / "runs/source-smoke-input/summary.json", logger)
        smoke.write_receipt(out / "inputs.json", inputs)
        with (out / "resolved-config.yaml").open("x") as f:
            smoke.yaml.safe_dump(json.loads(json.dumps(smoke.cfg, default=str)), f, sort_keys=False)
        if args.route == "overlay":
            sys.path.insert(0, str(repo))
            from overlays.dsert import Interventions, build
            settings = Interventions()
            model = build(smoke.cfg.MODEL, len(smoke.cfg.CLASS_NAMES), dataset, settings)
            interventions = dict(suppress_event=settings.suppress_event, suppress_radar=settings.suppress_radar)
        else:
            model = smoke.build_network(smoke.cfg.MODEL, len(smoke.cfg.CLASS_NAMES), dataset)
            interventions = dict(suppress_event=False, suppress_radar=False)
        smoke.coverage(model, private / "checkpoint_epoch_20.pth", out)
        audit = dict(route=args.route, interventions=interventions, seed=seed,
                     deterministic_algorithms=cuda_determinism(),
                     cudnn_deterministic=torch.backends.cudnn.deterministic,
                     cudnn_benchmark=torch.backends.cudnn.benchmark,
                     pythonhashseed=os.environ.get("PYTHONHASHSEED"),
                     cublas_workspace_config=os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
                     parameter_count=sum(p.numel() for p in model.parameters()),
                     model_type=type(model).__module__ + "." + type(model).__name__)
        audit["state_after_load"] = digest(model.state_dict())
        trace = {}
        modules = [
            ("RGB", model.camera.img_backbone), ("thermal", model.camera.thermal_backbone),
            ("event", model.camera.event_backbone), ("radar_3d", model.lidar.backbone3d_radar),
            ("proposal_head", model.lidar.dense_head), ("x_conv3_fusion", model.lidar.roi_head.crossattention_head),
            ("density_query_fusion", model.lidar.roi_head.crossattention_pointhead),
        ]

        def trace_module(name):
            def record(_, args, output):
                item = trace.setdefault(name, {"calls": 0})
                item["calls"] += 1
                if name == "proposal_head":
                    item["tensors"] = digest({k: output[k] for k in ("rois", "roi_scores", "roi_labels")})
                if name in ("x_conv3_fusion", "density_query_fusion"):
                    item["tensors"] = digest({"fused": output})
            return record

        first = []
        def before_forward(module, inputs):
            audit["state_before_forward"] = digest(module.state_dict())
            assert audit["state_after_load"] == audit["state_before_forward"]
            assert not module.training and not torch.is_grad_enabled()
            tensors = inputs[0]
            audit["gpu_inputs"] = digest(dict(points=tensors["points"], radar=tensors["points_radar"],
                                               **{"{}.{}".format(key, camera): x
                                                  for key in ("images", "intrinsic", "extrinsic", "image_shape")
                                                  for camera, x in tensors[key].items()}))
            torch.cuda.synchronize()
            first.append(time.perf_counter())

        def after_forward(module, inputs, output):
            torch.cuda.synchronize()
            audit["observed_forward_seconds"] = time.perf_counter() - first[0]
            audit["state_after_forward"] = digest(module.state_dict())
            audit["trace"] = trace
            smoke.write_receipt(out / "audit.json", audit)
            assert audit["state_before_forward"] == audit["state_after_forward"]
            for name in ("RGB", "thermal", "event", "radar_3d", "proposal_head", "x_conv3_fusion"):
                assert trace[name]["calls"] == 1, name
            assert "density_query_fusion" not in trace

        hooks = [module.register_forward_hook(trace_module(name)) for name, module in modules]
        hooks += [model.register_forward_pre_hook(before_forward), model.register_forward_hook(after_forward)]
        try:
            smoke.forward(model, batch, out)
        finally:
            for hook in hooks:
                hook.remove()


if __name__ == "__main__":
    main()
