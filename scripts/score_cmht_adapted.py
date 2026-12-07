"""Compare one completed adaptation fold with its sealed frozen predictions."""
import argparse
import json
import pickle
from pathlib import Path

import numpy as np

from upstream_eval import WaymoDetectionMetricsEstimator
from waymo_vehicle_eval import evaluate


def read_frames(folder, drive):
    frames = []
    for path in sorted(folder.glob(drive + "-*-frames.pkl")):
        with path.open("rb") as stream:
            frames.extend(pickle.load(stream))
    keys = [(row["drive"], row["frame"]) for row in frames]
    if not keys or keys != sorted(set(keys)) or any(key[0] != drive for key in keys):
        raise ValueError("Missing, duplicate or out-of-order holdout frames in " + str(folder))
    return keys, frames


def score(frozen, adapted, method, drive):
    frozen_keys, frozen_rows = read_frames(frozen, drive)
    adapted_keys, adapted_rows = read_frames(adapted, drive)
    with (frozen / "frozen-target-ap.json").open() as stream:
        baseline, = [row for row in json.load(stream) if row["drive"] == drive]
    if frozen_keys != adapted_keys or len(frozen_keys) != baseline["frame_count"]:
        raise ValueError("Adapted and frozen holdout memberships differ")
    truth = [row["truth"] for row in frozen_rows]
    for expected, row in zip(truth, adapted_rows):
        if any(not np.array_equal(expected[key], row["truth"][key])
               for key in ("gt_boxes_livox", "name")):
            raise ValueError("Adapted ground truth differs from the sealed frozen labels")
    estimator = WaymoDetectionMetricsEstimator(iou_overrides={"Vehicle": 0.50})
    metrics = evaluate(estimator, [row["predictions"] for row in adapted_rows], truth)
    if baseline["gt_boxes"] != metrics["gt_boxes"]:
        raise ValueError("Ground-truth counts differ from frozen scoring")
    ap = metrics["vehicle_ap"]
    metrics.update(method=method, drive=drive, frozen_vehicle_ap=baseline["vehicle_ap"],
                   recovery_points=None if ap is None else 100*(ap-baseline["vehicle_ap"]))
    if method in ("heatmap", "capacity"):
        from collections import Counter
        from diagnose_recovery import diagnose
        diagnostics = {}
        for label, rows in (("frozen", frozen_rows), ("adapted", adapted_rows)):
            total = Counter()
            for row in rows:
                counts, _ = diagnose(row)
                total.update(counts)
            if total["gt"] != baseline["gt_boxes"]:
                raise ValueError("Diagnostic label count differs from official scoring")
            diagnostics[label] = dict(proposal_hits=total["proposal_hits"],
                                      proposal_recall=total["proposal_hits"]/total["gt"],
                                      matched_vehicle_labels=total["tp"],
                                      unmatched_score_ge_05=total["score_ge_0.5_fp"])
        if diagnostics["frozen"]["proposal_hits"] != baseline["proposal_hits"]:
            raise ValueError("Diagnostic proposal hits differ from the frozen reference")
        metrics["diagnostics"] = diagnostics
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frozen", type=Path)
    parser.add_argument("adapted", type=Path)
    parser.add_argument("method", choices=("A3", "A4", "heatmap", "capacity"))
    parser.add_argument("drive")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = score(args.frozen, args.adapted, args.method, args.drive)
    args.output.write_text(json.dumps(result, indent=2))
    print("ADAPTED_TARGET_AP", json.dumps(result), flush=True)
