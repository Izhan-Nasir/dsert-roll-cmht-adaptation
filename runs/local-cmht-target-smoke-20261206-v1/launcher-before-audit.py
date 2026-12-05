"""Prepare a converted target batch; a real forward requires explicit execution."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import sys

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from overlays.dsert import Interventions, build, configure_dataset
from convert_cmht_geometry import SAMPLES

spec = importlib.util.spec_from_file_location("source_smoke", str(
    REPO/"runs/local-source-smoke-input-20261206-v1/smoke.py"))
smoke = importlib.util.module_from_spec(spec)
spec.loader.exec_module(smoke)
torch = smoke.torch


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
    receipt = dict(drive=drive, original_frame=frame, flags=vars(switches),
                   tensors={key: dict(shape=list(value.shape), dtype=str(value.dtype), finite=True)
                            for key,value in fields.items()},
                   source_gt_count=len(row["cmht_original"]), processed_gt_count=int(batch["gt_boxes"].shape[1]),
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
    with torch.no_grad():
        for drive in ([args.drive] if args.drive else SAMPLES):
            for frame in ([args.frame] if args.frame is not None else SAMPLES[drive]):
                if frame not in SAMPLES[drive]:
                    parser.error("Only the converted geometry samples are supported here")
                dataset, batch, switches, receipt = inspect_batch(root, drive, frame)
                print(json.dumps(receipt,sort_keys=True), flush=True)
                if args.execute_forward:
                    out = args.output.resolve()
                    private = (Path.home()/"dsert-build/private-cmht-geometry-20261206-v1").resolve()
                    assert private in out.parents
                    out.mkdir(mode=0o700)
                    model = build(smoke.cfg.MODEL, len(smoke.cfg.CLASS_NAMES), dataset, switches)
                    weights = Path.home()/"dsert-build/private-source-smoke-20261206-v1/checkpoint_epoch_20.pth"
                    smoke.coverage(model, weights, out)
                    before = {key: smoke.hashlib.sha256(value.detach().numpy().tobytes()).hexdigest()
                              for key,value in model.state_dict().items()}
                    smoke.forward(model,batch,out)
                    assert before == {key: smoke.hashlib.sha256(value.detach().cpu().numpy().tobytes()).hexdigest()
                                      for key,value in model.state_dict().items()}
                    smoke.write_receipt(out/"verified-target-forward.json",dict(receipt,detector_executed=True,
                                             state_unchanged=True))
