import os
import sys
import json
import runpy
import hashlib
from pathlib import Path
from collections import defaultdict
from time import perf_counter

import numpy as np

repo = Path(os.environ["REPO"])
root = Path(os.environ["RUN"])
scoring = Path(os.environ["SCORE"])
out = Path(os.environ["OUT"])

m3 = repo / "runs/local-m3-20261206-v1"
bulk = repo / "runs/local-bulk-acquisition-20261206-v1"

sys.path[:0] = [
    str(m3),
    str(bulk),
    str(repo / "scripts")
]

from bulk_io import (
    load, verify_file, verify_complete,
    manifest, file_hash, require
)

manifest(
    bulk / "scoring-contract-v1.json",
    "8b2d0cddeb5e07bda8ba25588820f89d2c4dc638354e699dddd799248a7fa488"
)

manifest(
    scoring / "scoring-inputs.json",
    "1e29fca1b3b59b81c7c643f798f4fc45cf9d2b5362a53266f3d17d706213d57d"
)

import score

print("===== PINNED EVALUATOR FIXTURES =====", flush=True)

runpy.run_path(str(m3 / "scoring-fixtures.py"))

inputs = load(scoring / "scoring-inputs.json")

assert inputs["version"] == "native-shared-stage-v1"
assert inputs["production_root"] == str(root)

budget = load(
    repo / "runs/local-source-annotation-contract-20261206-v1/bulk-budget.json"
)["shards"]

data = defaultdict(list)
gt_counts = defaultdict(int)
source_gt = {}
source_s5 = {}

equal_final = 0
max_box_delta = 0.
max_score_delta = 0.

started = perf_counter()

print("===== COLLECT VERIFIED SCORING INPUTS =====", flush=True)

for mode in score.SOURCE + ("CMHT",):
    physical_mode = "S5" if mode == "SE" else mode
    production = root / physical_mode

    native = load(
        production / "resolved-config.json"
    )["config"]["CLASS_NAMES"]

    vehicle = native.index("Vehicle") + 1

    sealed = {}

    for spec in budget:
        if (spec["dataset"] == "target") != (mode == "CMHT"):
            continue

        shard = production / (
            "shard-%02d" % spec["shard"]
        )

        receipt = verify_complete(
            shard, spec["plan_sha256"]
        )

        records = load(shard / "frames.json")

        assert len(records) == receipt["frames"] == spec["frames"]

        for key, entry in records.items():
            assert key not in sealed
            sealed[key] = (
                shard / entry["artifact"],
                entry
            )

    records = inputs["modes"][mode]

    assert set(records) == set(sealed)

    for key, entry in records.items():
        original_path, original = sealed[key]

        if mode in ("S5", "SE"):
            assert entry["source_sha256"] == original["sha256"]
            assert entry["source_artifact"] == str(original_path)
        else:
            assert entry["path"] == str(original_path)
            assert entry["sha256"] == original["sha256"]

        path = Path(entry["path"])
        verify_file(path, entry)

        name, frame = key.rsplit("/", 1)

        with np.load(str(path), allow_pickle=False) as record:
            gt = record["gt_boxes"]
            pd = record["pred_boxes"][:, :7]

            assert len(gt) == len(record["gt_names"])
            assert len(gt) == len(record["gt_lidar_points"])
            assert np.isfinite(gt).all()

            valid_gt = (
                (record["gt_names"] == "Vehicle")
                & score.region_mask(gt)
            )

            valid_pd = (
                (record["pred_labels"] == vehicle)
                & score.region_mask(pd)
            )

            # Preserve the existing evaluator's
            # class-agnostic top-100 proposal rule.
            props = record["rois"][0, :, :7]
            scores = record["roi_scores"][0]

            valid = np.flatnonzero(
                (props[:, 3:6] > 0).all(axis=1)
            )

            top = valid[
                np.argsort(
                    -scores[valid],
                    kind="mergesort"
                )[:100]
            ]

            group = name if mode == "CMHT" else mode

            data[group].append((
                name,
                int(frame),
                gt[valid_gt],
                pd[valid_pd],
                record["pred_scores"][valid_pd],
                props[top],
                record["gt_lidar_points"][valid_gt]
            ))

            gt_counts[group] += int(valid_gt.sum())

            if mode != "CMHT":
                labels = tuple(
                    record[k].copy()
                    for k in (
                        "gt_boxes", "gt_names",
                        "gt_roll_pitch_yaw",
                        "gt_lidar_points"
                    )
                )

                if mode == "S5":
                    source_gt[key] = labels
                else:
                    assert all(
                        np.array_equal(a, b)
                        for a, b in zip(source_gt[key], labels)
                    ), ("Source GT differs", key, mode)

            if mode == "S5":
                source_s5[key] = tuple(
                    record[k].copy()
                    for k in (
                        "pred_boxes", "pred_scores", "pred_labels"
                    )
                )

            elif mode == "SE":
                old = source_s5[key]
                new = tuple(
                    record[k]
                    for k in (
                        "pred_boxes", "pred_scores", "pred_labels"
                    )
                )

                equal_final += int(all(
                    np.array_equal(a, b)
                    for a, b in zip(old, new)
                ))

                if all(a.shape == b.shape
                       for a, b in zip(old, new)):

                    if old[0].size:
                        max_box_delta = max(
                            max_box_delta,
                            float(np.abs(old[0]-new[0]).max())
                        )

                    if old[1].size:
                        max_score_delta = max(
                            max_score_delta,
                            float(np.abs(old[1]-new[1]).max())
                        )

    print(mode, "collected:", len(records), flush=True)

groups = score.SOURCE + score.DRIVES

for group in groups:
    data[group].sort(key=lambda r: (r[0], r[1]))

    assert len({
        (r[0], r[1]) for r in data[group]
    }) == len(data[group])

assert [len(data[k]) for k in groups] == [
    352, 352, 352, 3377, 3108, 1864, 647
]

for name in score.SOURCE:
    assert [
        (r[0], r[1]) for r in data[name]
    ] == [
        (r[0], r[1]) for r in data["S5"]
    ]

# Reconcile against the pre-inference annotation audit.
assert all(gt_counts[k] == 504 for k in score.SOURCE)

assert sum(
    gt_counts[k] for k in score.DRIVES
) == 6648

assert sum(
    not len(r[2]) for r in data["S5"]
) == 64

assert len({r[0] for r in data["S5"]}) == 22

print("Eligible Vehicle GT counts:", dict(gt_counts), flush=True)

audit = {
    "gt_counts": dict(gt_counts),
    "s5_se_exact_final_prediction_frames": equal_final,
    "s5_se_max_ordered_box_delta_same_shape": max_box_delta,
    "s5_se_max_ordered_score_delta_same_shape": max_score_delta,
    "collection_seconds": perf_counter() - started,
    "scoring_inputs_sha256": file_hash(
        scoring / "scoring-inputs.json"
    ),
    "evaluator_sha256": file_hash(m3 / "score.py"),
    "bootstrap_sha256": file_hash(m3 / "bootstrap.py"),
    "execution_protocol": "native-shared-stage-v1"
}

with (out / "input-audit.json").open("x") as f:
    json.dump(audit, f, indent=2)

# Redirect only input collection and result destination.
# The existing AP and recall implementations remain unchanged.
score.collect = lambda: data
score.HERE = out

print("===== BASELINE AP AND PROPOSAL RECALL =====", flush=True)

score.main()

results = load(out / "point-estimates.json")

print(json.dumps(results, indent=2), flush=True)

print("===== BOOTSTRAP RUNTIME BENCHMARK =====", flush=True)

import bootstrap

bootstrap.collect = lambda: data
bootstrap.HERE = out

bootstrap.sample()

timing = load(out / "bootstrap-timing.json")

print(json.dumps(timing, indent=2), flush=True)

print("===== BASELINE POINT ESTIMATES COMPLETE =====")
print("Evaluation root:", out)
print("GPU forwards: 0")
print("Training updates: 0")
