"""Pool the verified shards within each held-out CMHT drive before measuring AP."""
import json
import pickle
from pathlib import Path

from upstream_eval import WaymoDetectionMetricsEstimator
from waymo_vehicle_eval import evaluate
from proposal_recall import proposal_counts


def score_all(plan, baselines, inputs=Path("/kaggle/input")):
    estimator = WaymoDetectionMetricsEstimator(iou_overrides={"Vehicle": 0.50})
    results = []
    for drive_plan in plan["drives"]:
        drive = drive_plan["drive"]
        frames = []
        expected_ids = []
        for k, group in enumerate(drive_plan["raw_groups"], 1):
            paths = list(inputs.rglob("{}-{}-frames.pkl".format(drive, k)))
            if len(paths) != 1:
                raise ValueError("Expected one prediction file for {} shard {}".format(drive, k))
            with paths[0].open("rb") as stream:
                rows = pickle.load(stream)
            ids = [r["frame"] for r in rows]
            if (len(rows) != group["frames"] or sorted(set(ids)) != ids or
                    (ids[0], ids[-1]) != (group["first"], group["last"]) or
                    any(r["drive"] != drive for r in rows)):
                raise ValueError("Unexpected target frames for " + drive)
            expected_ids.extend(ids)
            frames.extend(rows)
        if len(set(expected_ids)) != drive_plan["eligible"]:
            raise ValueError("Incomplete drive membership")
        result = evaluate(estimator, [r["predictions"] for r in frames], [r["truth"] for r in frames])
        counts = [proposal_counts(r) for r in frames]
        hits, total = map(sum, zip(*counts))
        if total != result["gt_boxes"]:
            raise ValueError("Proposal and AP ground-truth counts differ")
        result.update(proposal_hits=int(hits), proposal_recall=None if not total else hits/total)
        matched = "SE" if drive == "dusk_clear_0" else "SER"
        ap = result["vehicle_ap"]
        result.update(drive=drive, matched_control=matched,
                      total_drop_points=None if ap is None else 100*(baselines["S5"]-ap),
                      matched_drop_points=None if ap is None else 100*(baselines[matched]-ap))
        results.append(result)
        print("FROZEN_TARGET_AP", json.dumps(result), flush=True)
    Path("/kaggle/working/frozen-target-ap.json").write_text(json.dumps(results, indent=2))
