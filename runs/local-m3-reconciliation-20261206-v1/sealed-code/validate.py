import os
import sys
import json
import copy
import hashlib
import importlib.util
from pathlib import Path
from types import MethodType
from contextlib import ExitStack
from unittest.mock import patch
from time import perf_counter

import numpy as np
import builtins
import cv2

repo = Path(os.environ["REPO"])
out = Path(os.environ["OUT"])

spec = importlib.util.spec_from_file_location(
    "trace",
    str(repo / "runs/local-m3-frame76-diagnostic-20261206-v1/trace.py")
)
trace = importlib.util.module_from_spec(spec)
spec.loader.exec_module(trace)

smoke = trace.smoke
torch = trace.torch

import spconv.pytorch as spconv

trace.manifest(
    repo / "runs/local-bulk-acquisition-20261206-v1/scoring-contract-v1.json",
    trace.PIN
)

source = Path(os.environ["DETECTOR_SOURCE"]).resolve()

assert source in Path(smoke.al3d_det.__file__).resolve().parents
assert smoke.subprocess.check_output(
    ["git", "-C", str(source), "rev-parse", "HEAD"]
).decode().strip() == smoke.REV

os.chdir(str(source / "detection/tools"))
smoke.cfg_from_yaml_file(smoke.CONFIG, smoke.cfg)

for name in (smoke.CONFIG, smoke.cfg.DATA_CONFIG["_BASE_CONFIG_"]):
    assert Path(name).read_bytes() == smoke.subprocess.check_output(
        ["git", "-C", str(source), "show", "HEAD:detection/tools/" + name]
    )

smoke.cfg.ROOT_DIR = source / "detection"
smoke.cfg.TAG = Path(smoke.CONFIG).stem
smoke.cfg.EXP_GROUP_PATH = "det_model_cfgs/dsert"

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

expected = trace.load(
    repo / "runs/local-suppression-verification-20261206-v1/S5-audit.json"
)["state_before"]

def clone(x):
    if torch.is_tensor(x):
        return x.detach().clone()
    if isinstance(x, spconv.SparseConvTensor):
        return spconv.SparseConvTensor(
            x.features.detach().clone(),
            x.indices.detach().clone(),
            x.spatial_shape,
            x.batch_size
        )
    if isinstance(x, dict):
        return {k: clone(v) for k, v in x.items()}
    if isinstance(x, list):
        return [clone(v) for v in x]
    if isinstance(x, tuple):
        return tuple(clone(v) for v in x)
    return copy.deepcopy(x)

def digest(x):
    h = hashlib.sha256()

    def visit(v):
        if isinstance(v, spconv.SparseConvTensor):
            visit(v.indices)
            visit(v.features)
            visit(list(v.spatial_shape))
            visit(v.batch_size)
        elif torch.is_tensor(v):
            visit(v.detach().cpu().numpy())
        elif isinstance(v, np.ndarray):
            h.update(str(v.dtype).encode())
            h.update(str(v.shape).encode())
            h.update(v.tobytes())
        elif isinstance(v, dict):
            for k in sorted(v):
                h.update(str(k).encode())
                visit(v[k])
        elif isinstance(v, (tuple, list)):
            for item in v:
                visit(item)
        else:
            h.update(repr(v).encode())

    visit(x)
    return h.hexdigest()

def dataset(mode):
    flags = trace.Interventions(mode == "SE", False)
    ds = smoke.DSERTTrainingDataset(
        smoke.cfg.DATA_CONFIG,
        smoke.cfg.CLASS_NAMES,
        str(trace.INPUT),
        training=False,
        logger=smoke.common_utils.create_logger(rank=0)
    )
    trace.configure_dataset(ds, flags)
    assert ds.sweep_count == [0, 0]
    assert not ds.training
    return ds

def prepare(ds, key, event):
    matches = [
        i for i, row in enumerate(ds.infos)
        if (row["sequence_name"], row["sample_idx"]) == key
    ]
    assert len(matches) == 1

    access = []
    with patch.object(
        builtins, "open",
        trace.audit.record_open(
            builtins.open, "open", access, trace.INPUT)
    ), patch.object(
        np, "load",
        trace.audit.record_open(
            np.load, "numpy.load", access, trace.INPUT)
    ), patch.object(
        cv2, "imread",
        trace.audit.record_open(
            cv2.imread, "cv2.imread", access, trace.INPUT)
    ):
        batch = ds.collate_batch([ds[matches[0]]])

    assert batch["batch_size"] == 1
    assert int(batch["frame_id"][0]) == key[1]

    cameras = {"camera_0", "camera_1"}
    if event:
        cameras.add("camera_2")
    else:
        assert not any(
            "/VOXEL_L/" in item["path"]
            or "/rectified_EVENT_L/" in item["path"]
            for item in access
        )

    assert set(batch["images"]) == cameras
    return batch

def common_inputs(batch):
    result = {}
    for k in (
        "points", "points_radar", "gt_boxes",
        "voxel_coords", "voxel_coords_radar",
        "voxels", "voxels_radar",
        "voxel_num_points", "voxel_num_points_radar"
    ):
        if k in batch:
            result[k] = batch[k]

    for k in ("images", "intrinsic", "extrinsic", "image_shape"):
        result[k] = {
            c: batch[k][c]
            for c in ("camera_0", "camera_1")
        }
    return digest(result)

def values(pred, proposals):
    result = {
        k: pred[0][k].detach().cpu().numpy().copy()
        for k in ("pred_boxes", "pred_scores", "pred_labels")
    }
    result.update({
        k: proposals[k].detach().cpu().numpy().copy()
        for k in ("rois", "roi_scores", "roi_labels")
    })
    assert all(np.isfinite(v).all() for v in result.values())
    return result

def compare(a, b):
    report = {}
    for k in a:
        x, y = a[k], b[k]
        exact = np.array_equal(x, y)
        same = x.shape == y.shape

        report[k] = {
            "exact": bool(exact),
            "shape_match": same,
            "passed": bool(
                same and (
                    exact if "labels" in k else
                    np.allclose(y, x, rtol=1e-5, atol=1e-6)
                )
            )
        }

        if same and x.size:
            report[k]["max_abs"] = float(
                np.abs(x.astype(np.float64) -
                       y.astype(np.float64)).max()
            )
    return report

np.random.seed(1024)
torch.manual_seed(1024)

ds5 = dataset("S5")
dse = dataset("SE")

model = trace.build(
    smoke.cfg.MODEL,
    len(smoke.cfg.CLASS_NAMES),
    ds5
)

smoke.coverage(
    model,
    trace.HOME / "private-source-smoke-20261206-v1/checkpoint_epoch_20.pth",
    out
)

coverage = trace.load(out / "checkpoint-coverage.json")
assert coverage["matched"] == coverage["expected"] == 1320
assert coverage["parameter_count"] == 121712405

model.cuda().eval()

assert not model.training
assert all(p.dtype == torch.float32 for p in model.parameters())
assert trace.audit.parity.digest(model.state_dict()) == expected

lidar = model.lidar
roi = lidar.roi_head

assert len(lidar.module_list) == 11
assert lidar.module_list[-1] is roi

# This candidate deliberately uses the original native VFE.
assert lidar.vfe.forward.__func__ is type(lidar.vfe).forward

fusion = (roi.crossattention_head, roi.crossattention_pointhead)
native_fusion = [part.forward for part in fusion]

required = (
    "rois", "roi_scores", "roi_labels",
    "multi_scale_3d_features",
    "multi_scale_3d_strides"
)

optional = (
    "has_class_labels", "batch_cls_preds",
    "batch_box_preds", "cls_preds_normalized",
    "batch_pred_labels", "batch_index"
)

frames = [
    ("Clear/2025_04_15_08_25_27", 67),
    ("Clear/2025_04_01_16_11_05", 76)
]

reports = []

with torch.no_grad():
    for key in frames:
        started = perf_counter()
        torch.cuda.reset_peak_memory_stats()

        print("START FRAME", key, flush=True)

        b5 = prepare(ds5, key, True)
        be = prepare(dse, key, False)

        assert common_inputs(b5) == common_inputs(be)

        saved = {}
        s5_proposals = {}

        def capture_stage(module, inputs):
            batch = inputs[0]
            assert all(k in batch for k in required)
            assert not saved

            saved.update({
                k: clone(batch[k])
                for k in required + optional
                if k in batch
            })

        def capture_proposals(module, inputs, output):
            s5_proposals.update({
                k: clone(output[k])
                for k in ("rois", "roi_scores", "roi_labels")
            })

        # Run S5 normally and capture the actual pre-ROI boundary.
        for part, original in zip(fusion, native_fusion):
            part.forward = original

        with ExitStack() as stack:
            stack.callback(
                roi.register_forward_pre_hook(capture_stage).remove
            )
            stack.callback(
                roi.register_forward_hook(capture_proposals).remove
            )
            smoke.load_data_to_gpu(b5)
            pred5, _ = model(b5)

        result5 = values(pred5, s5_proposals)

        shared_hash = digest(saved)

        # SE uses its independently prepared event-free input.
        # Reuse only the range-stage outputs from S5.
        for part in fusion:
            part.forward = MethodType(
                trace.forward_without_event, part
            )

        smoke.load_data_to_gpu(be)
        be = model.camera.img_backbone(be)
        be = model.camera.thermal_backbone(be)

        assert "camera_2" not in be["images"]
        assert all(
            "camera_2" not in layer
            for layer in be["image_features"].values()
            if isinstance(layer, dict)
        )

        be.update(clone(saved))
        assert digest({k: be[k] for k in saved}) == shared_hash

        fusion_audit = {}

        with ExitStack() as stack:
            trace.audit.audit_fusion(
                stack, roi.crossattention_head, True, fusion_audit
            )
            be = roi(be)

        pred_e, _ = lidar(be, end=True)
        result_e = values(pred_e, be)

        # Hard gate: the paired proposals must be exactly identical.
        for k in ("rois", "roi_scores", "roi_labels"):
            assert np.array_equal(result5[k], result_e[k]), k

        assert digest(saved) == shared_hash

        assert fusion_audit["before_gate"]["camera_2"]["nonzero"] == 0
        assert fusion_audit["after_gate"]["camera_2"]["nonzero"] == 0

        # Independent native SE reference.
        independent = prepare(dse, key, False)
        smoke.load_data_to_gpu(independent)

        pred_ref, _ = trace._forward_with_suppression(
            model, independent,
            trace.Interventions(True, False)
        )

        result_ref = values(pred_ref, independent)

        assert trace.audit.parity.digest(
            model.state_dict()
        ) == expected

        torch.cuda.synchronize()

        frame = str(key[1])

        np.savez_compressed(
            str(out / (frame + "-S5.npz")), **result5
        )
        np.savez_compressed(
            str(out / (frame + "-SE-shared.npz")), **result_e
        )
        np.savez_compressed(
            str(out / (frame + "-SE-independent.npz")),
            **result_ref
        )

        report = {
            "frame": key,
            "shared_proposals_exact": True,
            "shared_range_state_unchanged": True,
            "shared_range_sha256": shared_hash,
            "common_inputs_exact": True,
            "event_slot_zero_before_and_after_gate": True,
            "checkpoint_unchanged": True,
            "proposal_count": int(np.count_nonzero(
                (result5["rois"][..., 3:6] > 0).all(-1)
            )),
            "S5_detections": len(result5["pred_boxes"]),
            "SE_detections": len(result_e["pred_boxes"]),
            "independent_SE_comparison": compare(
                result_ref, result_e
            ),
            "seconds": perf_counter() - started,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved()
        }

        reports.append(report)

        with (out / (frame + "-report.json")).open("x") as f:
            json.dump(report, f, indent=2)

        print(json.dumps(report, indent=2), flush=True)

with (out / "complete.json").open("x") as f:
    json.dump({
        "version": "native-shared-stage-preview-1",
        "frames": reports,
        "full_detector_forwards": 4,
        "additional_shared_roi_refinements": 2,
        "production_approved": False,
        "training_executed": False
    }, f, indent=2)

print("SHARED STAGE VALIDATION COMPLETE", flush=True)
