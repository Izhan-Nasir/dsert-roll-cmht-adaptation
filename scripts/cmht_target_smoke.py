"""Prepare a converted target batch; a real forward requires explicit execution."""
import argparse
import builtins
from contextlib import ExitStack
from time import perf_counter
from unittest.mock import patch
import cv2
import importlib.util
import json
import os
from pathlib import Path
import sys

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from overlays.dsert import Interventions, build, configure_dataset
from convert_cmht_geometry import SAMPLES, region_mask, vector, CLASSES

spec = importlib.util.spec_from_file_location("source_smoke", str(
    REPO/"runs/local-source-smoke-input-20261206-v1/smoke.py"))
smoke = importlib.util.module_from_spec(spec)
spec.loader.exec_module(smoke)
torch = smoke.torch
audit_spec = importlib.util.spec_from_file_location("suppression_audit", str(
    REPO/"runs/local-suppression-verification-20261206-v1/verify.py"))
audit = importlib.util.module_from_spec(audit_spec)
audit_spec.loader.exec_module(audit)
APPROVED = {"dusk_clear_0": 90, "night_rain_0": 0, "night_rain_1": 0, "night_rain_2": 326}


def inspect_batch(root, drive, frame):
    switches = Interventions(suppress_event=True, suppress_radar=drive != "dusk_clear_0")
    dataset = smoke.DSERTTrainingDataset(smoke.cfg.DATA_CONFIG, smoke.cfg.CLASS_NAMES, str(root),
                                         training=False, logger=smoke.common_utils.create_logger(rank=0))
    if dataset.sweep_count != [0, 0] or dataset.training:
        raise ValueError("Converted pose is a local single-sweep placeholder only")
    configure_dataset(dataset, switches)
    matches = [i for i, row in enumerate(dataset.infos)
               if row["sequence_name"] == drive and row["sample_idx"] == frame]
    if len(matches) != 1:
        raise ValueError("Expected one original CMHT frame")
    batch = dataset.collate_batch([dataset[matches[0]]])
    row = dataset.infos[matches[0]]
    assert batch["batch_size"] == 1 and int(batch["frame_id"][0]) == frame
    assert set(batch["images"]) == {"camera_0", "camera_1"}
    for cam, key in (("camera_0", "RGB_L"), ("camera_1", "Thermal_L")):
        np.testing.assert_array_equal(batch["intrinsic"][cam][0], row["calibration"][key]["intrinsic"])
        np.testing.assert_array_equal(batch["extrinsic"][cam][0], row["calibration"]["Livox"][key])
    fields = {key: batch[key] for key in ("points", "points_radar", "gt_boxes")}
    fields.update({key+"."+cam: tensor for key in ("images","intrinsic","extrinsic")
                   for cam,tensor in batch[key].items()})
    assert all(np.isfinite(value).all() for value in fields.values())
    assert bool(len(batch["points_radar"])) != switches.suppress_radar
    raw_path = root.parents[1] / drive
    assert frame in json.loads((raw_path / "frame-ids.json").read_text())["eligible"]
    index = json.loads((REPO/"runs/local-cmht-geometry-20261206-v1/manifest-summary.json").read_text())
    assert smoke.sha256(raw_path/"manifest.json") == index["drives"][drive]["manifest_sha256"]
    raw_label = next(f for f in (raw_path/"raw/label").glob("*.json") if int(f.stem) == frame)
    assert json.loads(raw_label.read_text()) == row["cmht_original"]
    sensor_hashes = {name: smoke.sha256(root/"processed_data"/path) for name,path in row["sensor"].items()}
    for cam, name in (("RGB_L","front"),("Thermal_L","ir")):
        original = json.loads((raw_path/"raw/calib/camera"/(name+".json")).read_text())
        np.testing.assert_array_equal(row["calibration"]["Livox"][cam], np.array(original["extrinsic"]).reshape(4,4))
        np.testing.assert_array_equal(row["calibration"][cam]["intrinsic"], np.array(original["intrinsic"]).reshape(3,3))
    if not switches.suppress_radar:
        ir = row["calibration"]["Livox"]["Thermal_L"]
        np.testing.assert_array_equal(row["calibration"]["Radar"]["Thermal_L"],ir)
        np.testing.assert_allclose(np.linalg.inv(ir) @ ir,np.eye(4),atol=1e-10)
    counts = [o for o in row["cmht_original"] if CLASSES.get(o["obj_type"]) == "Vehicle"]
    vehicle_centers = np.array([vector(o["psr"]["position"]) for o in counts]).reshape(-1,3)
    ranges = {}
    for key, attr in (("points","intensity"),("points_radar","doppler")):
        points = batch[key]
        ranges[key] = dict(count=len(points),order=["batch","x","y","z",attr],
                           attribute_min_max=[float(points[:,4].min()),float(points[:,4].max())] if len(points) else [])
    receipt = dict(drive=drive, original_frame=frame, flags=vars(switches),
                   tensors={key: dict(shape=list(value.shape), dtype=str(value.dtype), finite=True)
                            for key,value in fields.items()},
                   hashes=sensor_hashes, raw_annotation_sha256=smoke.sha256(raw_label),
                   original_classes=[o["obj_type"] for o in row["cmht_original"]], vehicle_count=len(counts),
                   vehicle_in_proposed_region=int(region_mask(vehicle_centers).sum()), point_features=ranges,
                   calibration_verified=True, source_gt_count=len(row["cmht_original"]), processed_gt_count=int(batch["gt_boxes"].shape[1]),
                   parameter_checks="deferred with detector execution", detector_executed=False)
    return dataset, batch, switches, receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--converted", type=Path, required=True)
    parser.add_argument("--drive", choices=list(SAMPLES))
    parser.add_argument("--frame", type=int)
    parser.add_argument("--execute-forward", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    root = args.converted.resolve()
    source = Path(os.environ["DETECTOR_SOURCE"]).resolve()
    assert source in Path(smoke.al3d_det.__file__).resolve().parents
    assert smoke.subprocess.check_output(["git","-C",str(source),"rev-parse","HEAD"]).decode().strip() == smoke.REV
    os.chdir(str(source / "detection/tools"))
    smoke.cfg_from_yaml_file(smoke.CONFIG, smoke.cfg)
    for filename in (smoke.CONFIG, smoke.cfg.DATA_CONFIG["_BASE_CONFIG_"]):
        assert Path(filename).read_bytes() == smoke.subprocess.check_output(
            ["git","-C",str(source),"show","HEAD:detection/tools/"+filename])
    smoke.cfg.ROOT_DIR = source / "detection"
    smoke.cfg.TAG = Path(smoke.CONFIG).stem
    smoke.cfg.EXP_GROUP_PATH = "det_model_cfgs/dsert"
    np.random.seed(1024)
    if args.execute_forward and (args.drive is None or args.frame is None or args.output is None):
        parser.error("A future approved forward requires one explicit drive, frame, and private output")
    if args.frame is not None and args.drive is None:
        parser.error("--frame requires --drive")
    if args.execute_forward and APPROVED.get(args.drive) != args.frame:
        parser.error("This forward approval covers only the exact four named drive/frame pairs")
    torch.manual_seed(1024)
    with torch.no_grad():
        for drive in ([args.drive] if args.drive else SAMPLES):
            for frame in ([args.frame] if args.frame is not None else SAMPLES[drive]):
                access = []
                started = perf_counter()
                with patch.object(builtins,"open",audit.record_open(builtins.open,"open",access,root)), \
                     patch.object(np,"load",audit.record_open(np.load,"numpy.load",access,root)), \
                     patch.object(cv2,"imread",audit.record_open(cv2.imread,"cv2.imread",access,root)):
                    dataset, batch, switches, receipt = inspect_batch(root, drive, frame)
                input_seconds = perf_counter()-started
                print(json.dumps(receipt,sort_keys=True), flush=True)
                if not args.execute_forward:
                    continue
                paths = [item["path"] for item in access]
                assert not any("/VOXEL_L/" in path or "/rectified_EVENT_L/" in path for path in paths)
                assert any("/RADAR_Tilted/" in path for path in paths) == (not switches.suppress_radar)
                assert all(any("/"+kind+"/" in path for path in paths) for kind in
                           ("LIDAR_LIVOX_Tilted","rectified_crop_RGB_L","rectified_THERMAL_L"))
                out = args.output.resolve()
                private = (Path.home()/"dsert-build/private-cmht-geometry-20261206-v1").resolve()
                assert private in out.parents
                out.mkdir(mode=0o700)
                smoke.write_receipt(out/"file-access.json",access)
                smoke.write_receipt(out/"inputs.json",receipt)
                with (out/"resolved-config.yaml").open("x") as file:
                    smoke.yaml.safe_dump(json.loads(json.dumps(smoke.cfg,default=str)),file,sort_keys=False)
                initialized = perf_counter()
                model = build(smoke.cfg.MODEL, len(smoke.cfg.CLASS_NAMES), dataset, switches)
                weights = Path.home()/"dsert-build/private-source-smoke-20261206-v1/checkpoint_epoch_20.pth"
                smoke.coverage(model, weights, out)
                coverage = json.loads((out/"checkpoint-coverage.json").read_text())
                assert coverage["matched"] == coverage["expected"] == 1320 and coverage["parameter_count"] == 121712405
                before = audit.parity.digest(model.state_dict())
                assert before == json.loads((REPO/"runs/local-suppression-verification-20261206-v1/S5-audit.json").read_text())["state_before"]
                initialization_seconds = perf_counter()-initialized
                execution, fusion, radar = {}, {}, {}
                def count(name):
                    def hook(*_):
                        execution[name] = execution.get(name,0)+1
                    return hook
                with ExitStack() as stack:
                    for name in ("img_backbone","thermal_backbone","event_backbone"):
                        stack.callback(getattr(model.camera,name).register_forward_pre_hook(count(name)).remove)
                    for name in ("vfe_radar","backbone3d_radar","map_to_bev_radar","backbone2d_radar","dense_head"):
                        stack.callback(getattr(model.lidar,name).register_forward_pre_hook(count(name)).remove)
                    audit.audit_fusion(stack,model.lidar.roi_head.crossattention_head,True,fusion)
                    stack.callback(model.lidar.roi_head.crossattention_pointhead.register_forward_pre_hook(count("density_query")).remove)
                    audit.radar_audit(stack,model.lidar,radar,switches.suppress_radar)
                    try:
                        smoke.forward(model,batch,out)
                    finally:
                        smoke.write_receipt(out/"execution.json",dict(modules=execution,x_conv3=fusion,radar=radar))
                assert execution["img_backbone"] == execution["thermal_backbone"] == execution["dense_head"] == 1
                assert execution.get("event_backbone",0) == execution.get("density_query",0) == 0
                for name in ("vfe_radar","backbone3d_radar","map_to_bev_radar","backbone2d_radar"):
                    assert execution.get(name,0) == int(not switches.suppress_radar)
                assert fusion["before_gate"]["camera_2"]["nonzero"] == fusion["after_gate"]["camera_2"]["nonzero"] == 0
                if switches.suppress_radar:
                    assert receipt["point_features"]["points_radar"]["count"] == 0
                    assert len(radar["sparse_radar_channels"]) == 5
                after = audit.parity.digest(model.state_dict())
                assert before == after
                with np.load(str(out/"private-outputs.npz"),allow_pickle=False) as saved:
                    assert all(np.isfinite(saved[key]).all() for key in saved.files)
                    assert (saved["pred_boxes"][:,3:6] > 0).all()
                    dims = saved["rois"][...,3:6]
                    assert ((dims > 0).all(-1) | (dims == 0).all(-1)).all()
                smoke.write_receipt(out/"verified-target-forward.json",dict(
                    receipt, detector_executed=True, state_before=before, state_after=after,
                    state_unchanged=True, input_seconds=input_seconds, initialization_seconds=initialization_seconds,
                    end_to_end_seconds=perf_counter()-started))
