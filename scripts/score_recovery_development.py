"""Score the candidate and frozen reference on identical development frames."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from proposal_recall import proposal_counts
from score_cmht_adapted import read_frames
from upstream_eval import WaymoDetectionMetricsEstimator
from waymo_vehicle_eval import evaluate


def score(frozen, split, folder, output=None):
    manifest = json.loads(split.read_text())
    result = {"split_sha256": hashlib.sha256(split.read_bytes()).hexdigest(), "scores": {}}
    estimator = WaymoDetectionMetricsEstimator(iou_overrides={"Vehicle": 0.50})
    for drive, partitions in sorted(manifest.items()):
        _, base = read_frames(frozen, drive)
        lookup = {r["frame"]: r for r in base}
        for group, frames in (("validation", partitions["validation"]), ("train_sample", partitions["train"][:64])):
            keys, adapted = read_frames(folder/group, drive)
            if [frame for _, frame in keys] != frames:
                raise ValueError("Evaluation frame membership differs from manifest")
            baseline = [lookup[frame] for frame in frames]
            truth = [r["truth"] for r in baseline]
            for actual, ref in zip(adapted, truth):
                if any(not np.array_equal(actual["truth"][key], ref[key]) for key in ("gt_boxes_livox","name")):
                    raise ValueError("Label mismatch in development evaluation")
            measurement = {}
            for label, rows in (("frozen", baseline), ("adapted", adapted)):
                metrics = evaluate(estimator, [r["predictions"] for r in rows], truth)
                hits = sum(proposal_counts(r)[0] for r in rows)
                metrics["proposal_hits"] = hits
                metrics["proposal_recall"] = hits / metrics["gt_boxes"] if metrics["gt_boxes"] else None
                from diagnose_recovery import diagnose
                metrics["unmatched_score_ge_0.5"] = sum(diagnose(r)[0]["score_ge_0.5_fp"] for r in rows)
                measurement[label] = metrics
            ap = measurement["adapted"]["vehicle_ap"]
            measurement["gain_points"] = None if ap is None else 100*(ap-measurement["frozen"]["vehicle_ap"])
            result["scores"].setdefault(group, {})[drive] = measurement
    gains = [v["gain_points"] for v in result["scores"]["validation"].values()]
    if len(gains) != 3 or None in gains:
        raise ValueError("All three validation AP gains required for selection")
    result["mean_validation_gain_points"] = sum(gains)/3
    path = output if output is not None else folder/"development-ap.json"
    path.write_text(json.dumps(result, indent=2))
    print("DEVELOPMENT_AP", json.dumps(result), flush=True)


if __name__ == "__main__":
    score(*map(Path, sys.argv[1:]))
