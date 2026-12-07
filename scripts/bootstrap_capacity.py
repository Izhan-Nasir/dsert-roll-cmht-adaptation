"""Paired, within-drive block intervals for the four saved capacity rotations."""
import json
from pathlib import Path

import numpy as np
import tensorflow as tf
from waymo_open_dataset.metrics.ops import py_metrics_ops

from bootstrap_frozen import blocks, dusk_clock, interval
from score_cmht_adapted import read_frames
from upstream_eval import WaymoDetectionMetricsEstimator, limit_period
from waymo_vehicle_eval import region_mask


def prepare(rows, truth):
    field, boxes = ("truth", "gt_boxes_livox") if truth else ("predictions", "boxes_lidar")
    result = []
    for row in rows:
        item = row[field]
        box = np.asarray(item[boxes], dtype=np.float32)[:, :7]
        keep = region_mask(box) & (np.asarray(item["name"]) == "Vehicle")
        box = box[keep]
        box[:, 6] = limit_period(box[:, 6], offset=0.5, period=2*np.pi)
        score = np.ones(len(box), np.float32) if truth else np.asarray(item["score"], np.float32)[keep]
        result.append((box, score))
    return result


def pack(frames, units):
    result = []
    for unit in units:
        boxes, scores = zip(*(frames[i] for i in unit))
        ids = np.repeat(np.arange(len(unit), dtype=np.int64), [len(box) for box in boxes])
        result.append((np.concatenate(boxes), np.concatenate(scores), ids))
    return result


def sample(packed, draw, stride):
    boxes, scores, ids = zip(*(packed[i] for i in draw))
    return np.concatenate(boxes), np.concatenate(scores), np.concatenate(
        [frame + j*stride for j, frame in enumerate(ids)])


class Scorer:
    def __init__(self):
        tf.compat.v1.disable_eager_execution()
        ph = tf.compat.v1.placeholder
        self.p = (ph(tf.float32, [None, 7]), ph(tf.float32, [None]), ph(tf.int64, [None]))
        self.g = (ph(tf.float32, [None, 7]), ph(tf.int64, [None]))
        pb, ps, pi = self.p
        gb, gi = self.g
        config = WaymoDetectionMetricsEstimator(iou_overrides={"Vehicle": 0.5}).build_config()
        output = py_metrics_ops.detection_metrics(
            prediction_bbox=pb, prediction_score=ps, prediction_frame_id=pi,
            prediction_type=tf.ones_like(pi, dtype=tf.uint8),
            prediction_overlap_nlz=tf.zeros_like(pi, dtype=tf.bool),
            ground_truth_bbox=gb, ground_truth_frame_id=gi,
            ground_truth_type=tf.ones_like(gi, dtype=tf.uint8),
            ground_truth_difficulty=tf.ones_like(gi, dtype=tf.uint8),
            config=config.SerializeToString())
        self.ap = output[0][0]
        self.session = tf.compat.v1.Session()

    def score(self, predicted, truth):
        if not len(truth[0]):
            return np.nan
        if not len(predicted[0]):
            return 0.0
        feed = dict(zip(self.p + self.g, predicted + (truth[0], truth[2])))
        return float(self.session.run(self.ap, feed))


def run():
    inputs, out = Path("/kaggle/input"), Path("/kaggle/working")
    summary, = inputs.rglob("capacity-rotations-summary.json")
    frozen, = inputs.rglob("frozen-target-ap.json")
    clock = dusk_clock(inputs)
    rows = json.loads(summary.read_text())["drives"]
    expected = {"night_rain_2": 647, "night_rain_1": 1864, "night_rain_0": 3108, "dusk_clear_0": 3377}
    if len(rows) != 4 or {r["drive"]: r["frame_count"] for r in rows} != expected:
        raise ValueError("Unexpected rotation membership")
    scorer = Scorer()
    report = {"comparison": "capacity minus frozen, AP points", "replicates": 1000,
              "seed": 2026, "primary_width": 100, "widths": {}}
    for width in (100, 50, 200):
        curves = []
        detail = {}
        for number, receipt in enumerate(sorted(rows, key=lambda row: row["drive"])):
            drive = receipt["drive"]
            keys, baseline = read_frames(frozen.parent, drive)
            other, fit = read_frames(summary.parent/"capacity"/drive, drive)
            if keys != other or len(keys) != expected[drive]:
                raise ValueError("Unpaired frames in " + drive)
            for a, b in zip(baseline, fit):
                if any(not np.array_equal(a["truth"][k], b["truth"][k]) for k in ("name", "gt_boxes_livox")):
                    raise ValueError("Unpaired ground truth in " + drive)
            ids = [fid for _, fid in keys]
            dusk = drive == "dusk_clear_0"
            units = blocks(ids, clock[ids] if dusk else ids, width*100 if dusk else width, 500 if dusk else 1)
            stride = max(map(len, units))
            gt = pack(prepare(baseline, True), units)
            models = [pack(prepare(frames, False), units) for frames in (baseline, fit)]
            def scores(draw):
                truth = sample(gt, draw, stride)
                return [scorer.score(sample(model, draw, stride), truth) for model in models]
            observed = scores(range(len(units)))
            if not np.allclose(observed, [receipt["frozen_vehicle_ap"], receipt["vehicle_ap"]], atol=1e-6, rtol=0):
                raise ValueError("Full-drive scores disagree with the saved receipt: " + repr(observed))
            rng = np.random.RandomState(2026 + number)
            values = []
            for step in range(1000):
                a, b = scores(rng.randint(len(units), size=len(units)))
                values.append(100*(b-a))
                if (step+1) % 100 == 0:
                    print("PAIRED_DRAWS", width, drive, step+1, flush=True)
            curves.append(values)
            detail[drive] = dict(interval(np.asarray(values)), blocks=len(units),
                                 gain_points=receipt["recovery_points"])
        mean = interval(np.mean(curves, axis=0))
        report["widths"][str(width)] = dict(drives=detail, equal_drive_mean=mean)
        name = "capacity-paired-interval.json" if width == 200 else "capacity-paired-primary-and-progress.json"
        (out/name).write_text(json.dumps(report, indent=2, allow_nan=False))
        print("CAPACITY_INTERVAL", width, mean, flush=True)


if __name__ == "__main__":
    run()
