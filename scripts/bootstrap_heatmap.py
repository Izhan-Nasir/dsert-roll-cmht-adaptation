"""Paired block uncertainty for the frozen and heatmap predictions on night_rain_2."""
import json
import os
from pathlib import Path

import numpy as np
from bootstrap_frozen import ap, blocks, interval, selected_indices
from score_cmht_adapted import read_frames
from upstream_eval import WaymoDetectionMetricsEstimator


def run(inputs, out):
    drive = "night_rain_2"
    adapted_path, = inputs.rglob("adapted-target-ap.json")
    frozen_path, = inputs.rglob("frozen-target-ap.json")
    receipt = json.loads(adapted_path.read_text())
    keys, frozen = read_frames(frozen_path.parent, drive)
    adapted_keys, adapted = read_frames(adapted_path.parent, drive)
    if (receipt["method"], receipt["drive"], receipt["frame_count"]) != ("heatmap", drive, len(keys)):
        raise ValueError("Unexpected held-out receipt")
    if keys != adapted_keys or len(keys) != 647:
        raise ValueError("Unpaired held-out frames")
    truth = [row["truth"] for row in frozen]
    for expected, row in zip(truth, adapted):
        if any(not np.array_equal(expected[k], row["truth"][k]) for k in ("name", "gt_boxes_livox")):
            raise ValueError("Unpaired held-out labels")
    est = WaymoDetectionMetricsEstimator(iou_overrides={"Vehicle": 0.50})
    models = [[row["predictions"] for row in rows] for rows in (frozen, adapted)]
    base = [ap(est, model, truth, range(len(keys))) for model in models]
    if not np.allclose(base, [receipt["frozen_vehicle_ap"], receipt["vehicle_ap"]], rtol=0, atol=1e-6):
        raise ValueError("Full-frame AP disagrees with the saved receipt")
    ids = [fid for _, fid in keys]
    result = {"seed": 2026, "drive": drive, "primary_width": 100, "recovery_points": 100*(base[1]-base[0]),
              "frame_count": len(ids), "widths": {}}
    for width in (100, 50, 200):
        units = blocks(ids, ids, width, 1)
        rng = np.random.RandomState(2026)
        draws = rng.randint(len(units), size=(1000, len(units)))
        path = out / ("paired-draws-{}.json".format(width))
        values = json.loads(path.read_text()) if path.exists() else []
        for draw in draws[len(values):]:
            idx = selected_indices(units, draw)
            first, second = [ap(est, model, truth, idx) for model in models]
            gain = 100 * (second - first)
            values.append(float(gain) if np.isfinite(gain) else None)
            if len(values) % 25 == 0:
                tmp = path.with_suffix(".tmp")
                tmp.write_text(json.dumps(values, allow_nan=False))
                os.replace(str(tmp), str(path))
                print("PAIRED_DRAWS", width, len(values), flush=True)
        result["widths"][str(width)] = dict(blocks=len(units), **interval(np.asarray(values, dtype=float)))
        name = "paired-recovery.json" if width == 200 else "paired-recovery-partial.json"
        (out/name).write_text(json.dumps(result, indent=2))
        print("PAIRED_INTERVAL", width, result["widths"][str(width)], flush=True)


if __name__ == "__main__":
    run(Path("/kaggle/input"), Path("/kaggle/working"))
