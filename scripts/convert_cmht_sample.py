"""Convert the bounded Kaggle target sample to source-loader inputs."""
import json
import os
from pathlib import Path

import cv2
import numpy as np
from kaggle_cmht_audit import ARCHIVES, WORK, read_cloud


def convert_sample():
    records = json.loads((WORK / "target-sample.json").read_text())
    root = WORK / "converted"
    summary = []
    for drive in ARCHIVES:
        ids = {r["frame"] for r in records if r["drive"] == drive}
        assert len(ids) == 1
        frame = ids.pop()
        raw = WORK / drive
        target = root / "processed_data" / drive
        target.mkdir(parents=True)
        sensors, calibration = {}, {"Livox": {}}
        counts = {}
        for sensor, feature in (("lidar", "intensity"), ("radar", "doppler")):
            if sensor == "radar" and drive != "dusk_clear_0":
                continue
            points, audit = read_cloud((raw / (sensor + ".pcd")).read_bytes())
            array = np.empty(len(points), dtype=[(k, "<f4") for k in ("x", "y", "z", feature)])
            for i, field in enumerate(array.dtype.names):
                array[field] = points[:, i]
            file = target / (sensor + ".npy")
            np.save(file, array, allow_pickle=False)
            sensors["livox_path" if sensor == "lidar" else "radar_path"] = drive + "/" + file.name
            counts[sensor] = audit
        for key, camera, source in (("rgb", "RGB_L", "front"), ("ir", "Thermal_L", "ir")):
            original = raw / (key + ".png")
            img = cv2.imread(str(original), cv2.IMREAD_UNCHANGED)
            if img is None:
                raise ValueError("Unreadable camera sample")
            cam = json.loads((raw / "calib/camera" / (source + ".json")).read_text())
            transform = np.asarray(cam["extrinsic"]).reshape(4, 4)
            intrinsic = np.asarray(cam["intrinsic"]).reshape(3, 3)
            calibration["Livox"][camera] = transform.tolist()
            calibration[camera] = dict(intrinsic=intrinsic.tolist(), shape=list(img.shape[:2][::-1]))
            os.link(original, target / original.name)
            sensors["rgb_left_path" if key == "rgb" else "thermal_left_path"] = drive + "/" + original.name
        if drive == "dusk_clear_0":
            # Release radar XYZ already uses the translated LiDAR coordinates.
            calibration["Radar"] = {"Thermal_L": calibration["Livox"]["Thermal_L"]}
        labels = json.loads((raw / "label.json").read_text())
        boxes, names = [], []
        for obj in labels:
            psr = obj["psr"]
            category = obj["obj_type"]
            if category in ("Car", "Truck", "Van", "Bus", "LongVehicle"):
                category = "Vehicle"
            elif category != "Pedestrian":
                continue
            boxes.append([psr[k][axis] for k in ("position", "scale") for axis in "xyz"]
                         + [psr["rotation"]["z"]])
            names.append(category)
        info = dict(sensor=sensors, calibration=calibration, sample_idx=0, sequence_len=1,
                    sequence_name=drive, original_frame=frame, pose=np.eye(4).tolist(),
                    annos=dict(name=names, gt_boxes_livox=boxes))
        (target / "info.json").write_text(json.dumps(info, allow_nan=False))
        summary.append(dict(drive=drive, original_frame=frame, points=counts,
                            vehicles=names.count("Vehicle"), pedestrians=names.count("Pedestrian")))
    (root / "target-conversion.json").write_text(json.dumps(summary, indent=2))
    print("TARGET_CONVERTED", json.dumps(summary), flush=True)


convert_sample()
