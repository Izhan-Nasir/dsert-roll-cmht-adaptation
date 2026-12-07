"""Diagnose frozen CMHT predictions on development drives using native frame IDs."""
import json
import pickle
from collections import Counter
from pathlib import Path

import numpy as np
from proposal_recall import bev_polygon, intersection_area
from waymo_vehicle_eval import region_mask


DRIVES = {"dusk_clear_0": 3377, "night_rain_0": 3108, "night_rain_1": 1864}


def overlaps(truth, boxes):
    """Pairwise upright 3D IoU; reject disjoint circumscribed circles first."""
    result = np.zeros((len(truth), len(boxes)))
    for i, g in enumerate(truth):
        radius = (np.hypot(g[3], g[4]) + np.hypot(boxes[:, 3], boxes[:, 4])) / 2
        candidates = np.flatnonzero(np.hypot(boxes[:, 0]-g[0], boxes[:, 1]-g[1]) <= radius)
        footprint = bev_polygon(g)
        for j in candidates:
            b = boxes[j]
            h = min(g[2]+g[5]/2, b[2]+b[5]/2) - max(g[2]-g[5]/2, b[2]-b[5]/2)
            if h > 0:
                inter = h * intersection_area(footprint, bev_polygon(b))
                result[i, j] = inter / (np.prod(g[3:6]) + np.prod(b[3:6]) - inter)
    return result


def split_frames(ids):
    cut = len(ids) - (len(ids)+4)//5
    first = ids[cut]
    return {"train": [i for i in ids[:cut] if i < first-100],
            "buffer": [i for i in ids[:cut] if i >= first-100], "validation": ids[cut:]}


def diagnose(row):
    # Use the official region and Vehicle mapping; this greedy attribution is
    # descriptive and does not replace the Waymo AP matching implementation.
    gt, pred = row["truth"], row["predictions"]
    g = gt["gt_boxes_livox"]
    g = g[(gt["name"] == "Vehicle") & region_mask(g), :7].astype(float)
    b = pred["boxes_lidar"]
    keep = (pred["name"] == "Vehicle") & region_mask(b)
    order = np.argsort(-pred["score"][keep], kind="mergesort")
    scores = pred["score"][keep][order]
    final = overlaps(g, b[keep][order, :7].astype(float))
    proposal = overlaps(g, row["proposal_boxes"][:, :7].astype(float))
    used = set()
    counts, by_range = Counter(), [Counter() for _ in range(3)]
    for j, score in enumerate(scores):
        choices = [i for i in np.flatnonzero(final[:, j] >= 0.5) if i not in used]
        if choices:
            used.add(max(choices, key=lambda i: final[i, j]))
            label = "tp"
        else:
            label = "fp"
        counts[label] += 1
        if score >= 0.5:
            counts["score_ge_0.5_" + label] += 1
    for i, box in enumerate(g):
        covered = bool(np.any(proposal[i] >= 0.5))
        if i in used:
            reason = "detected"
        elif not covered:
            reason = "miss_without_proposal"
        elif np.any(final[i] >= 0.5):
            reason = "miss_assignment_conflict"
        elif np.any(final[i] >= 0.1):
            reason = "miss_near_final_box"
        else:
            reason = "miss_without_near_final_box"
        band = int(np.searchsorted([20., 40.], np.hypot(*box[:2]), side="right"))
        for acc in (counts, by_range[band]):
            acc[reason] += 1
            acc["gt"] += 1
            acc["proposal_hits"] += int(covered)
    return counts, by_range


def run(inputs, out):
    receipt, = inputs.rglob("frozen-target-ap.json")
    baselines = {r["drive"]: r for r in json.loads(receipt.read_text())}
    manifest, report = {}, {}
    for drive, expected in DRIVES.items():
        rows = []
        for path in sorted(receipt.parent.glob(drive+"-*-frames.pkl")):
            with path.open("rb") as stream:
                rows.extend(pickle.load(stream))
        ids = [row["frame"] for row in rows]
        if len(ids) != expected or sorted(set(ids)) != ids or any(r["drive"] != drive for r in rows):
            raise ValueError("Unexpected frame membership for " + drive)
        manifest[drive] = split_frames(ids)
        validation = set(manifest[drive]["validation"])
        total, ranges = Counter(), [Counter() for _ in range(3)]
        audit = Counter()
        for row in rows:
            counts, bands = diagnose(row)
            audit.update(counts)
            if row["frame"] in validation:
                total.update(counts)
                for accumulator, band in zip(ranges, bands):
                    accumulator.update(band)
        if any(audit[k] != baselines[drive][field] for k, field in
               (("gt","gt_boxes"), ("proposal_hits","proposal_hits"))):
            raise ValueError("Proposal/label counts disagree with sealed score for " + drive)
        report[drive] = {"validation_frames": len(validation), "validation": total,
                         "by_range_m": dict(zip(("0_to_20","20_to_40","40_to_70"), ranges))}
        print("DEVELOPMENT_VALIDATION", drive, json.dumps(total), flush=True)
    (out/"recovery-split.json").write_text(json.dumps(manifest))
    (out/"recovery-diagnostics.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    run(Path("/kaggle/input"), Path("/kaggle/working"))
