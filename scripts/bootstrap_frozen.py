"""Paired source-sequence and CMHT block bootstrap for frozen AP differences."""
import json
import pickle
import zipfile
from pathlib import Path

import numpy as np

from upstream_eval import WaymoDetectionMetricsEstimator
from waymo_vehicle_eval import evaluate


def load(path):
    with path.open("rb") as file:
        return pickle.load(file)


def source_frames(inputs):
    s5 = list(inputs.rglob("pilot-frames.pkl"))
    controls = {}
    for path in s5:
        mode = path.parent.name if path.parent.name in ("SE", "SER") else "S5"
        if mode in controls:
            raise ValueError("Duplicate source control " + mode)
        controls[mode] = load(path)
    keys, _, _ = controls["S5"]
    if len(keys) != 352 or len(set(keys)) != 352:
        raise ValueError("Unexpected source membership")
    sequences = {}
    for i, key in enumerate(keys):
        sequences.setdefault(str(Path(key).parent.parent), []).append(i)
    if len(sequences) != 22 or any(row[0] != keys for row in controls.values()):
        raise ValueError("Unpaired source sequences")
    return list(sequences.values()), {mode: row[1:] for mode, row in controls.items()}


def blocks(ids, positions, length, gap):
    result = []
    for i, position in enumerate(positions):
        if i == 0 or position - positions[i - 1] > gap or position - start >= length:
            result.append([])
            start = position
        result[-1].append(i)
    if len(ids) != sum(map(len, result)):
        raise ValueError("Incomplete bootstrap blocks")
    return result


def dusk_clock(inputs):
    path, = inputs.rglob("dusk_clear_0-2.zip")
    with zipfile.ZipFile(str(path)) as archive:
        name, = [name for name in archive.namelist() if name.endswith("/lidar/timestamp.txt")]
        times = np.fromstring(archive.read(name).decode(), sep=" ", dtype=np.int64)
    if len(times) != 4929 or np.any(np.diff(times) <= 0) or np.median(np.diff(times)) != 100:
        raise ValueError("Unexpected dusk clock")
    return times


def selected_indices(units, draw):
    return [index for unit in draw for index in units[unit]]


def ap(estimator, predictions, truth, indices):
    result = evaluate(estimator, [predictions[i] for i in indices], [truth[i] for i in indices])
    return np.nan if result["vehicle_ap"] is None else result["vehicle_ap"]


def interval(samples):
    valid = samples[np.isfinite(samples)]
    return dict(valid=int(len(valid)), replicates=int(len(samples)),
                ci95=None if not len(valid) else np.percentile(valid, [2.5, 97.5]).tolist())


def run():
    inputs = Path("/kaggle/input")
    output = Path("/kaggle/working")
    rng = np.random.RandomState(2026)
    estimator = WaymoDetectionMetricsEstimator(iou_overrides={"Vehicle": 0.5})
    sequences, controls = source_frames(inputs)
    draws = rng.randint(len(sequences), size=(1000, len(sequences)))
    source = {mode: np.asarray([ap(estimator, *frames, selected_indices(sequences, draw))
                               for draw in draws]) for mode, frames in sorted(controls.items())}
    report = {"seed": 2026, "source_sequences": len(sequences),
              "source_changes_points": {
                  "SE_minus_S5": interval(100 * (source["SE"] - source["S5"])),
                  "SER_minus_SE": interval(100 * (source["SER"] - source["SE"]))},
              "target": {}}
    print("BOOTSTRAP_SOURCE", report["source_changes_points"], flush=True)
    scores_path, = inputs.rglob("frozen-target-ap.json")
    times = dusk_clock(inputs)
    aggregates = {width: {"total": [], "matched": []} for width in (50, 100, 200)}
    for score in json.loads(scores_path.read_text()):
        drive = score["drive"]
        rows = [row for path in sorted(inputs.rglob(drive + "-*-frames.pkl")) for row in load(path)]
        ids = [row["frame"] for row in rows]
        if len(ids) != score["frame_count"] or sorted(set(ids)) != ids:
            raise ValueError("Unexpected frozen drive membership")
        predictions = [row["predictions"] for row in rows]
        truth = [row["truth"] for row in rows]
        dusk = drive == "dusk_clear_0"
        positions = times[ids] if dusk else ids
        report["target"][drive] = {}
        for width, aggregate in sorted(aggregates.items()):
            length = width * 100 if dusk else width
            units = blocks(ids, positions, length, 500 if dusk else 1)
            draws = rng.randint(len(units), size=(1000, len(units)))
            target = np.asarray([ap(estimator, predictions, truth, selected_indices(units, draw))
                                 for draw in draws])
            total = 100 * (source["S5"] - target)
            matched = 100 * (source[score["matched_control"]] - target)
            aggregate["total"].append(total)
            aggregate["matched"].append(matched)
            report["target"][drive][str(width)] = dict(
                unit="seconds" if dusk else "frames", length=length // 1000 if dusk else length,
                blocks=len(units), total_drop_points=interval(total), matched_drop_points=interval(matched))
            (output / "frozen-bootstrap-partial.json").write_text(json.dumps(report, indent=2))
            print("BOOTSTRAP_TARGET", drive, width, len(units), flush=True)
    report["mean_drop_points"] = {
        width: {key: interval(np.mean(values, axis=0)) for key, values in aggregate.items()}
        for width, aggregate in aggregates.items()}
    (output / "frozen-bootstrap.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    run()
