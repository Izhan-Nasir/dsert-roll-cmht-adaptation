"""Score CMHT transfer using the detector release's Vehicle Level-1 AP settings."""
import copy
import hashlib
import json
import pickle
from pathlib import Path

import numpy as np


DRIVES = {"dusk_clear_0": 3377, "night_rain_0": 3108, "night_rain_1": 1864,
          "night_rain_2": 647}
CLASSES = ["Vehicle", "Pedestrian", "Bike"]
EVALUATOR_SHA = "d4ba250e4f272224db218a408ba37be2543814188cded22b9a5c1123ff117393"


def read_rows(folder, drive):
    rows = []
    for path in sorted(folder.glob(drive + "-*-frames.pkl")):
        with path.open("rb") as stream:
            rows.extend(pickle.load(stream))
    keys = [r["frame"] for r in rows]
    if not keys or keys != sorted(set(keys)) or any(r["drive"] != drive for r in rows):
        raise ValueError("Missing or unordered predictions in " + str(folder))
    return rows


def evaluate_release(estimator, rows):
    # Upstream rewrites difficulty arrays and wraps headings. Preserve inputs.
    truth = [copy.deepcopy(r["truth"]) for r in rows]
    pred = [copy.deepcopy(r["predictions"]) for r in rows]
    total_gt = total_pred = missing_difficulty = 0
    for gt, pd in zip(truth, pred):
        for data, box_key in ((gt, "gt_boxes_livox"), (pd, "boxes_lidar")):
            boxes = np.asarray(data[box_key])
            if boxes.ndim != 2 or boxes.shape[1] < 7 or not np.isfinite(boxes[:, :7]).all():
                raise ValueError("Invalid stored boxes")
            if len(boxes) != len(data["name"]):
                raise ValueError("Names and boxes do not match")
        # Count the native radius rule for diagnostics, without prefiltering
        # either input to the official evaluator. The CMHT fallback maps to L1.
        eligible = ((np.asarray(gt["name"]) == "Vehicle") &
                    (np.linalg.norm(gt["gt_boxes_livox"][:, :2], axis=1) < 70.5))
        total_gt += int(eligible.sum())
        if gt.get("difficulty") is None:
            missing_difficulty += int(eligible.sum())
        total_pred += int(((np.asarray(pd["name"]) == "Vehicle") &
                           (np.linalg.norm(pd["boxes_lidar"][:, :2], axis=1) < 70.5)).sum())
    if not total_gt:
        raise ValueError("Vehicle AP is undefined on this cohort")
    if total_pred == 0:
        value = 0.0
    else:
        metrics = estimator.waymo_evaluation(pred, truth, class_name=CLASSES, distance_thresh=70.0,
                                             fake_gt_infos=False, fov_flag=False)
        value = float(metrics["OBJECT_TYPE_TYPE_VEHICLE_LEVEL_1/AP"][0])
    if not np.isfinite(value) or not 0 <= value <= 1.00001:
        raise ValueError("Unexpected AP value")
    return dict(vehicle_ap=value, frames=len(rows), eligible_vehicle_labels=total_gt,
                eligible_vehicle_predictions=total_pred, labels_without_difficulty=missing_difficulty)


def compare(estimator, baseline, candidate):
    if [r["frame"] for r in baseline] != [r["frame"] for r in candidate]:
        raise ValueError("Paired cohort differs")
    for a, b in zip(baseline, candidate):
        for key in ("name", "gt_boxes_livox", "difficulty"):
            if not np.array_equal(a["truth"].get(key), b["truth"].get(key)):
                raise ValueError("Ground truth or difficulty differs")
    frozen, adapted = [evaluate_release(estimator, group) for group in (baseline, candidate)]
    return dict(frozen=frozen, adapted=adapted, gain_points=100*(adapted["vehicle_ap"]-frozen["vehicle_ap"]))


def source_scores(estimator, inputs):
    """Restore source difficulty from the original pilot labels, joined by sensor path."""
    caches = sorted(inputs.rglob("pilot-frames.pkl"))
    if not caches:
        return {}
    import pickle5
    manifest_path, = inputs.rglob("pilot_manifest.json")
    content = manifest_path.read_bytes()
    if hashlib.sha256(content).hexdigest() != "b7098079146c92ee6b8001dd1e161fc3ae31975c73cfedaf3e2a250b2b84a674":
        raise ValueError("Unexpected source pilot manifest")
    labels, keys = {}, []
    for window in json.loads(content)["windows"]:
        keys.extend(p for p, _ in window["files"] if Path(p).parent.name == "LIDAR_LIVOX_Tilted")
        path = manifest_path.parent/"processed_data"/window["sequence"]/"label.pkl"
        with path.open("rb") as stream:
            original = pickle5.load(stream)
        for info in original["info"]:
            key = "/".join(Path(info["sensor"]["livox_path"]).parts[-4:])
            if key in labels:
                raise ValueError("Duplicate source annotation key")
            labels[key] = info["annos"]
    scores = {}
    for cache in caches:
        control = cache.parent.name if cache.parent.name in ("SE", "SER") else "S5"
        with cache.open("rb") as stream:
            saved_keys, predictions, truth = pickle.load(stream)
        if control in scores or list(saved_keys) != keys or len(keys) != 352 or len(predictions) != len(truth) or len(truth) != 352:
            raise ValueError("Unexpected source cache membership")
        rows = []
        for key, pd, gt in zip(keys, predictions, truth):
            actual = labels[key]
            if any(not np.array_equal(gt[k], actual[k]) for k in ("gt_boxes_livox", "name")):
                raise ValueError("Source box or class mismatch after native annotation join")
            rows.append({"predictions": pd, "truth": actual})
        scores[control] = evaluate_release(estimator, rows)
    return scores


def run(inputs, output):
    import upstream_eval
    digest = hashlib.sha256(Path(upstream_eval.__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    if digest != EVALUATOR_SHA:
        raise ValueError("Private runtime evaluator differs from pinned upstream source: " + digest)
    estimator = upstream_eval.WaymoDetectionMetricsEstimator()
    frozen_file, = inputs.rglob("frozen-target-ap.json")
    dev_file, = [p for p in inputs.rglob("development-ap.json") if p.parent.parent.name == "heatmap"]
    dev = json.loads(dev_file.read_text())
    if dev["split_sha256"] != "2f96a92681cf2115399a91560bcd729d12ce4d1ad7b26d35e6022939faa8182b":
        raise ValueError("Unexpected historical validation split")
    result = dict(protocol="DSERT-RoLL release Vehicle Level-1 AP@0.50 on CMHT", evaluator_sha256=digest,
                  score_unit="fraction", difficulty="Release fallback when CMHT difficulty is absent",
                  validation={}, heldout={})
    for drive, count in sorted(DRIVES.items()):
        baseline = read_rows(frozen_file.parent, drive)
        if len(baseline) != count:
            raise ValueError("Incomplete frozen output")
        if drive in dev["scores"]["validation"]:
            valid = baseline[-((len(baseline)+4)//5):]
            subgroup = result["validation"][drive] = {}
            for folder in [dev_file.parent/"validation"] + [
                    p for p in inputs.rglob("validation") if p.is_dir() and p.parent.parent.name == "geometry"]:
                method = folder.parent.parent.name
                if method in subgroup:
                    raise ValueError("Duplicate validation method")
                subgroup[method] = compare(estimator, valid, read_rows(folder, drive))
        matches = [p for p in inputs.rglob("adapted-target-ap.json")
                   if p.parent.name == drive and p.parent.parent.name == "heatmap"]
        if len(matches) > 1 or (drive == "night_rain_2" and not matches):
            raise ValueError("Missing or duplicate held-out heatmap output for " + drive)
        if matches:
            result["heldout"][drive] = compare(estimator, baseline, read_rows(matches[0].parent, drive))
    methods = set.intersection(*(set(v) for v in result["validation"].values()))
    if any(set(v) != methods for v in result["validation"].values()):
        raise ValueError("Incomplete validation method coverage")
    result["mean_validation_gain_points"] = {
        m: float(np.mean([v[m]["gain_points"] for v in result["validation"].values()])) for m in sorted(methods)}
    result["source_pilot"] = source_scores(estimator, inputs)
    output.write_text(json.dumps(result, indent=2, allow_nan=False))
    print("RELEASE_CMHT_AP", json.dumps(result), flush=True)


if __name__ == "__main__":
    run(Path("/kaggle/input"), Path("/kaggle/working/release-cmht-ap.json"))
