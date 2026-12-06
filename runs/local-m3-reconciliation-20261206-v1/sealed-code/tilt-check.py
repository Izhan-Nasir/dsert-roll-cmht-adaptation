import os
import sys
import json
import hashlib
from pathlib import Path
from itertools import combinations, product
from collections import defaultdict
from time import perf_counter

import numpy as np
import cv2

from scipy.optimize import linear_sum_assignment
from scipy.spatial import ConvexHull

repo = Path(os.environ["REPO"])
root = Path(os.environ["SCORE"])
base = Path(os.environ["BASE"])
unc = Path(os.environ["UNC"])
out = Path(os.environ["OUT"])

sys.path[:0] = [
    str(repo / "runs/local-m3-20261206-v1"),
    str(repo / "runs/local-bulk-acquisition-20261206-v1"),
    str(repo / "scripts")
]

import score

from bulk_io import load, manifest, verify_file
from convert_cmht_geometry import rotation

started = perf_counter()

manifest(
    root / "scoring-inputs.json",
    "1e29fca1b3b59b81c7c643f798f4fc45cf9d2b5362a53266f3d17d706213d57d"
)

for name, sha in (
    ("confidence-intervals.json",
     "6f566d94a38d0648a05552a568f73729b97c80b2ca65429fa69a74a629643df2"),
    ("leave-one-unit.json",
     "e0d17e2d06153374e9048485dbab1dc24dccc56345b82bd31b084170d23557e5"),
    ("sensitivity-summary.json",
     "84df21ffcfb261ac4c5e4789a8641d627030a90fc6268a51850aaaac425db766"),
    ("complete.json",
     "125dc45adb266b47bc0aa92045f4b9295d6366e2019ca9a900a990fca21cb358")
):
    manifest(unc / name, sha)

manifest(
    base / "point-estimates.json",
    "b9fef460b97e989a0ca90c707fd7b1ee6e686bd134c0d2b42332b62d4364fc3c"
)

intervals = load(unc / "confidence-intervals.json")
sensitivity = load(unc / "sensitivity-summary.json")

print("===== BLOCK SIZE SENSITIVITY =====")

for width in ("50", "100", "200"):
    assert all(
        v["valid_replicates"] == 1000
        for v in intervals[width].values()
    )

    for name in (
        "event_loss",
        "additional_radar_loss",
        "equal_drive_mean/total_loss",
        "equal_drive_mean/residual_loss"
    ):
        print(width, name, intervals[width][name],
              "leave_one:", sensitivity[width][name])

cuts = np.asarray(
    score.PROTO.score_cutoffs,
    dtype=np.float32
)

assert len(cuts) == 101

signs = np.asarray(
    list(product((-0.5, 0.5), repeat=3))
)

triples = np.asarray(
    list(combinations(range(12), 3))
)

def rot(rpy):
    matrix = np.asarray(rotation(rpy), dtype=np.float64)

    assert matrix.shape == (3, 3)
    assert np.allclose(
        matrix.T @ matrix,
        np.eye(3),
        atol=1e-8
    )
    return matrix

def yaw_rotation(box):
    return rot((0., 0., float(box[6])))

def corners(box, matrix):
    return (signs * box[3:6]) @ matrix.T + box[:3]

def displacement(box, rpy):
    return float(np.linalg.norm(
        corners(box, rot(rpy)) -
        corners(box, yaw_rotation(box)),
        axis=1
    ).max())

def possible(a, b):
    va = np.prod(a[3:6])
    vb = np.prod(b[3:6])

    return (
        min(va, vb) >= .5 * max(va, vb)
        and np.linalg.norm(a[:3] - b[:3]) <=
        .5 * (
            np.linalg.norm(a[3:6]) +
            np.linalg.norm(b[3:6])
        )
    )

def yaw_iou(a, b):
    if not possible(a, b):
        return 0.

    dz = max(
        0.,
        min(a[2]+a[5]/2, b[2]+b[5]/2)
        - max(a[2]-a[5]/2, b[2]-b[5]/2)
    )

    if dz == 0:
        return 0.

    rect = lambda x: (
        (float(x[0]), float(x[1])),
        (float(x[3]), float(x[4])),
        float(np.degrees(x[6]))
    )

    _, polygon = cv2.rotatedRectangleIntersection(
        rect(a), rect(b)
    )

    if polygon is None:
        return 0.

    va = float(np.prod(a[3:6]))
    vb = float(np.prod(b[3:6]))

    inter = min(
        va, vb,
        abs(cv2.contourArea(polygon)) * dz
    )

    return inter / (va + vb - inter)

def full_iou(a, b, rotation_a, rotation_b):
    if not possible(a, b):
        return 0.

    # Intersection of the two oriented cuboids,
    # represented as twelve half-spaces.
    normals = []
    limits = []

    origin = (a[:3] + b[:3]) / 2

    for box, matrix in (
        (a, rotation_a),
        (b, rotation_b)
    ):
        for j in range(3):
            axis = matrix[:, j]

            for sign in (-1, 1):
                normal = sign * axis

                normals.append(normal)
                limits.append(
                    normal @ (box[:3] - origin)
                    + box[j+3] / 2
                )

    normals = np.asarray(normals)
    limits = np.asarray(limits)

    matrices = normals[triples]
    rhs = limits[triples]

    valid = np.abs(
        np.linalg.det(matrices)
    ) > 1e-10

    vertices = np.linalg.solve(
        matrices[valid],
        rhs[valid, :, None]
    )[..., 0]

    vertices = vertices[
        np.all(
            vertices @ normals.T <= limits + 1e-8,
            axis=1
        )
    ]

    vertices = np.unique(
        np.round(vertices, 9),
        axis=0
    )

    if len(vertices) < 4:
        return 0.

    if np.linalg.matrix_rank(
        vertices - vertices[0]
    ) < 3:
        return 0.

    va = float(np.prod(a[3:6]))
    vb = float(np.prod(b[3:6]))

    inter = min(
        va, vb,
        float(ConvexHull(vertices).volume)
    )

    return inter / (va + vb - inter)

def count_matches(iou, selected):
    if not len(selected) or not iou.shape[0]:
        return 0

    values = iou[:, selected]

    weights = np.where(
        values >= .5,
        values,
        0.
    )

    a, b = linear_sum_assignment(-weights)

    return int(np.count_nonzero(
        weights[a, b]
    ))

def curves(iou, scores):
    matched = np.zeros(len(cuts), dtype=np.int64)
    counts = np.zeros_like(matched)

    order = np.argsort(-scores, kind="mergesort")
    sorted_scores = scores[order]
    cache = {}

    for j, threshold in enumerate(cuts):
        n = int(np.count_nonzero(
            sorted_scores >= threshold
        ))

        if n not in cache:
            cache[n] = count_matches(iou, order[:n])

        matched[j] = cache[n]
        counts[j] = n

    return matched, counts

def matrix_for(gt, pred):
    values = np.zeros(
        (len(gt), len(pred)),
        dtype=np.float64
    )

    for i, g in enumerate(gt):
        for j, p in enumerate(pred):
            values[i, j] = yaw_iou(g, p)

    return values

def native_pr(frames):
    gt = np.concatenate(
        [r[0] for r in frames]
    ).astype(np.float32)

    pred = np.concatenate(
        [r[1] for r in frames]
    ).astype(np.float32)

    scores = np.concatenate(
        [r[2] for r in frames]
    ).astype(np.float32)

    def ids(column):
        return np.repeat(
            np.arange(len(frames), dtype=np.int64),
            [len(r[column]) for r in frames]
        )

    result = score.py_metrics_ops.detection_metrics(
        pred,
        np.full(len(pred), score.VEHICLE, np.uint8),
        scores,
        ids(1),
        np.zeros(len(pred), bool),
        gt,
        np.full(len(gt), score.VEHICLE, np.uint8),
        ids(0),
        np.ones(len(gt), np.uint8),
        score.CONFIG
    )

    # Legacy Waymo returns its precision-recall
    # tensor after AP and APH.
    pr = result[2].numpy()[score.LEVEL]

    assert pr.ndim == 2
    assert pr.shape[0] == len(cuts)
    assert pr.shape[1] >= 2

    return pr[:, :2]

def validate_native(frames, tp, counts):
    total_gt = sum(len(r[0]) for r in frames)

    assert total_gt > 0

    pr = native_pr(frames)

    recall = tp.astype(float) / total_gt

    precision = np.divide(
        tp.astype(float),
        counts,
        out=np.zeros(len(cuts)),
        where=counts > 0
    )

    error_recall = float(np.max(
        np.abs(pr[:, 1] - recall)
    ))

    valid = counts > 0

    error_precision = float(np.max(
        np.abs(
            pr[valid, 0] - precision[valid]
        )
    )) if valid.any() else 0.

    return {
        "max_recall_difference": error_recall,
        "max_precision_difference": error_precision,
        "passed": (
            error_recall <= 2e-5
            and error_precision <= 2e-5
        )
    }

def write(name, obj):
    with (out / name).open("x") as f:
        json.dump(obj, f, indent=2, allow_nan=False)

print("===== COMPANION MATCHER VALIDATION =====")

g = np.asarray(
    [20., 0., 0., 4., 2., 2., 0.]
)

p = g.copy()
p[0] += 1.

far = g.copy()
far[0] += 20.

# Known cuboid geometry cases.
assert np.isclose(yaw_iou(g, g), 1.)
assert np.isclose(yaw_iou(g, p), .6)
assert yaw_iou(g, far) == 0.

for a, b in (
    (g, g),
    (g, p),
    (g, far)
):
    assert abs(
        yaw_iou(a, b)
        - full_iou(
            a, b,
            yaw_rotation(a),
            yaw_rotation(b)
        )
    ) < 1e-6

tilted = rot((.10, .07, 0.))

assert np.isclose(
    full_iou(g, g, tilted, tilted),
    1.,
    atol=1e-6
)

# Native validation with TP, duplicate detection,
# false positive, and positive-GT empty frame.
fixtures = [
    (
        np.asarray([g]),
        np.asarray([g, p, far]),
        np.asarray([.91, .71, .41], np.float32)
    ),
    (
        np.asarray([g]),
        np.empty((0, 7)),
        np.empty(0, np.float32)
    )
]

tp = np.zeros(len(cuts), dtype=np.int64)
counts = np.zeros_like(tp)

for gt, pred, conf in fixtures:
    a, b = curves(matrix_for(gt, pred), conf)
    tp += a
    counts += b

validation = validate_native(
    fixtures, tp, counts
)

write("fixture-validation.json", validation)
print(validation, flush=True)

if not validation["passed"]:
    write("status.json", {
        "status": "companion_validation_failed",
        "primary_ap_unchanged": True,
        "secondary_result_accepted": False
    })
    raise SystemExit(2)

print("===== TARGET TILT SENSITIVITY =====")

records = load(
    root / "scoring-inputs.json"
)["modes"]["CMHT"]

groups = defaultdict(list)

for key, entry in records.items():
    drive, frame = key.rsplit("/", 1)
    groups[drive].append((int(frame), entry))

reports = {}
all_tail = 0

for drive in score.DRIVES:
    frames = []
    gt_count = 0
    tail_count = 0
    tail_frames = 0

    yaw_tp = np.zeros(len(cuts), dtype=np.int64)
    full_tp = np.zeros_like(yaw_tp)
    pd_count = np.zeros_like(yaw_tp)

    for frame, entry in sorted(groups[drive]):
        path = Path(entry["path"])
        verify_file(path, entry)

        with np.load(str(path), allow_pickle=False) as record:
            gt = record["gt_boxes"]
            pred = record["pred_boxes"][:, :7]

            keep_gt = (
                (record["gt_names"] == "Vehicle")
                & score.region_mask(gt)
            )

            keep_pd = (
                (record["pred_labels"] == 1)
                & score.region_mask(pred)
            )

            rpy = record["gt_roll_pitch_yaw"][keep_gt]
            gt = gt[keep_gt].astype(np.float64)
            pred = pred[keep_pd].astype(np.float64)
            conf = record["pred_scores"][keep_pd]

        assert rpy.shape == (len(gt), 3)

        gt_count += len(gt)

        frames.append((gt, pred, conf))

        yaw = matrix_for(gt, pred)
        full = yaw.copy()

        tail = [
            i for i, box in enumerate(gt)
            if displacement(box, rpy[i]) >= .10
        ]

        tail_count += len(tail)
        tail_frames += int(bool(tail))

        for i in tail:
            for j, box in enumerate(pred):
                full[i, j] = full_iou(
                    gt[i], box,
                    rot(rpy[i]),
                    yaw_rotation(box)
                )

        y, counts = curves(yaw, conf)

        yaw_tp += y
        pd_count += counts

        if tail:
            f, _ = curves(full, conf)
            full_tp += f
        else:
            full_tp += y

    validation = validate_native(
        frames, yaw_tp, pd_count
    )

    report = {
        "frames": len(frames),
        "eligible_gt": gt_count,
        "tail_gt": tail_count,
        "tail_frames": tail_frames,
        "native_yaw_validation": validation
    }

    all_tail += tail_count

    if validation["passed"]:
        delta = full_tp - yaw_tp

        report.update({
            "score_cutoffs": cuts.tolist(),
            "yaw_true_positives": yaw_tp.tolist(),
            "full_tail_true_positives": full_tp.tolist(),
            "prediction_counts": pd_count.tolist(),
            "max_absolute_tp_change": int(
                np.abs(delta).max()
            ),
            "max_absolute_recall_change_pp": float(
                100 * np.abs(delta).max() / gt_count
            )
        })

    reports[drive] = report
    write(drive + ".json", report)

    print({
        k: v for k, v in report.items()
        if not isinstance(v, list)
    }, flush=True)

baseline = load(base / "point-estimates.json")

assert all(
    reports[d]["eligible_gt"]
    == baseline["readings"][d]["gt"]
    for d in score.DRIVES
)

passed = (
    all_tail == 55
    and all(
        r["native_yaw_validation"]["passed"]
        for r in reports.values()
    )
)

write("status.json", {
    "status": (
        "validated_secondary_diagnostic"
        if passed else "secondary_not_validated"
    ),
    "tail_gt_total": all_tail,
    "expected_tail_gt": 55,
    "primary_ap_unchanged": True,
    "secondary_result_accepted": passed,
    "seconds": perf_counter() - started,
    "gpu_forwards": 0,
    "training_updates": 0
})

print("===== FINAL TILT STATUS =====")
print((out / "status.json").read_text())
