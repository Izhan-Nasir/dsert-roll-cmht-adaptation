import os
import json
import hashlib
from pathlib import Path
from time import perf_counter

import numpy as np

base = Path(os.environ["BASE"])
out = Path(os.environ["OUT"])

expected = {
    "point-estimates.json":
        "b9fef460b97e989a0ca90c707fd7b1ee6e686bd134c0d2b42332b62d4364fc3c",
    "bootstrap-timing.json":
        "c179918f1e9c9eedeb60a5464adc163a2dfdf9a3b64beb474c5279a1f1b9443d",
    "input-audit.json":
        "842e4f0ad844df199ec18cb365b3414b7ed15bb0ab52fad1740014f15a3f75e1"
}

for name, sha in expected.items():
    assert hashlib.sha256(
        (base / name).read_bytes()
    ).hexdigest() == sha

# Reuse the verified input collector, without
# repeating baseline scoring or timing benchmarks.
original = (base / "evaluate.py").read_text()
boundary = "# Redirect only input collection"

assert original.count(boundary) == 1

exec(compile(
    original.split(boundary)[0],
    str(base / "evaluate.py"),
    "exec"
))

import bootstrap

assert file_hash(m3 / "score.py") == \
    "b816cf28c0e1da4a11f68e1b557044676ed3351c1af07df7d2541fba4eaebbde"

assert file_hash(m3 / "bootstrap.py") == \
    "bc9b455091a9cf63bff5448cd322410d1ddb9874aac09e3fd87eaf50333af140"

baseline = load(base / "point-estimates.json")
point = {
    k: v["ap_points"]
    for k, v in baseline["readings"].items()
}

widths = (50, 100, 200)
inventories = {
    width: bootstrap.units(data, width)
    for width in widths
}

expected_blocks = load(
    base / "bootstrap-timing.json"
)["block_counts"]

for width in widths:
    assert {
        k: len(v)
        for k, v in inventories[width].items()
    } == expected_blocks[str(width)]

source_sequences = sorted({
    r[0] for r in data["S5"]
})

assert len(source_sequences) == 22

def contrasts(v):
    result = dict(v)

    result["event_loss"] = v["S5"] - v["SE"]
    result["additional_radar_loss"] = v["SE"] - v["SER"]
    result["combined_modality_loss"] = v["S5"] - v["SER"]

    for drive in score.DRIVES:
        matched = "SE" if drive == "dusk_clear_0" else "SER"

        result[drive + "/total_loss"] = \
            v["S5"] - v[drive]

        result[drive + "/matched_modality_loss"] = \
            v["S5"] - v[matched]

        result[drive + "/residual_loss"] = \
            v[matched] - v[drive]

    result["equal_drive_mean/ap"] = float(
        np.mean([v[d] for d in score.DRIVES])
    )

    for metric in (
        "total_loss",
        "matched_modality_loss",
        "residual_loss"
    ):
        result["equal_drive_mean/" + metric] = float(
            np.mean([
                result[d + "/" + metric]
                for d in score.DRIVES
            ])
        )

    return result

def get_ap(frames):
    value = score.ap(frames)
    return float(value) if value is not None else np.nan

point_metrics = contrasts(point)
names = sorted(point_metrics)

rng = np.random.RandomState(2026)

samples = {
    width: np.full((1000, len(names)), np.nan)
    for width in widths
}

started = perf_counter()

print("===== START 1000 BOOTSTRAP REPLICATES =====")

for replicate in range(1000):
    # One paired source draw, shared by all target
    # contrasts and block-size sensitivity analyses.
    source_draw = bootstrap.source_draw(data, rng)

    source_ap = {
        k: get_ap(source_draw[k])
        for k in score.SOURCE
    }

    for width in widths:
        readings = dict(source_ap)

        for drive in score.DRIVES:
            selected = bootstrap.drawn(
                inventories[width][drive], rng
            )

            readings[drive] = get_ap(selected)

        computed = contrasts(readings)

        samples[width][replicate] = [
            computed[k] for k in names
        ]

    if (replicate + 1) % 50 == 0:
        checkpoint = out / (
            "replicates-%04d.npz" % (replicate + 1)
        )

        np.savez_compressed(
            str(checkpoint),
            names=np.asarray(names),
            **{
                "width_" + str(w): samples[w][:replicate+1]
                for w in widths
            }
        )

        print({
            "completed_replicates": replicate + 1,
            "total_replicates": 1000,
            "elapsed_seconds": round(
                perf_counter() - started, 2
            )
        }, flush=True)

def summarize(column, estimate):
    valid = column[np.isfinite(column)]

    return {
        "estimate": float(estimate),
        "ci95": (
            np.percentile(
                valid, [2.5, 97.5]
            ).tolist() if len(valid) else None
        ),
        "valid_replicates": int(len(valid)),
        "valid_fraction": len(valid) / 1000.,
        "unestimable_replicates": 1000 - int(len(valid))
    }

intervals = {}

for width in widths:
    intervals[str(width)] = {
        name: summarize(
            samples[width][:, i],
            point_metrics[name]
        )
        for i, name in enumerate(names)
    }

with (out / "confidence-intervals.json").open("x") as f:
    json.dump(intervals, f, indent=2, allow_nan=False)

print("===== BOOTSTRAP COMPLETE =====")

print(json.dumps(intervals["100"], indent=2))

print("===== LEAVE-ONE-UNIT SENSITIVITY =====")

def safe(v):
    return {
        k: float(x) if np.isfinite(x) else None
        for k, x in v.items()
    }

leave_one = {
    "source": [],
    "target": {}
}

for sequence in source_sequences:
    reading = dict(point)

    for mode in score.SOURCE:
        reading[mode] = get_ap([
            r for r in data[mode]
            if r[0] != sequence
        ])

    leave_one["source"].append({
        "removed_sequence": sequence,
        "metrics": safe(contrasts(reading))
    })

for width in widths:
    leave_one["target"][str(width)] = {}

    for drive in score.DRIVES:
        blocks = inventories[width][drive]
        rows = []

        for removed in range(len(blocks)):
            selected = [
                row
                for i, block in enumerate(blocks)
                if i != removed
                for row in block
            ]

            reading = dict(point)
            reading[drive] = get_ap(selected)

            rows.append({
                "removed_block": removed,
                "removed_frames": len(blocks[removed]),
                "metrics": safe(contrasts(reading))
            })

        leave_one["target"][str(width)][drive] = rows

        print({
            "width": width,
            "drive": drive,
            "units_tested": len(rows)
        }, flush=True)

with (out / "leave-one-unit.json").open("x") as f:
    json.dump(leave_one, f, indent=2, allow_nan=False)

summary = {}

for width in widths:
    rows = leave_one["source"] + [
        row
        for drive in score.DRIVES
        for row in leave_one["target"][str(width)][drive]
    ]

    summary[str(width)] = {}

    for name in names:
        v = [
            row["metrics"][name]
            for row in rows
            if row["metrics"][name] is not None
        ]

        summary[str(width)][name] = {
            "minimum": min(v) if v else None,
            "maximum": max(v) if v else None,
            "estimable_cases": len(v),
            "unestimable_cases": len(rows) - len(v)
        }

with (out / "sensitivity-summary.json").open("x") as f:
    json.dump(summary, f, indent=2, allow_nan=False)

with (out / "complete.json").open("x") as f:
    json.dump({
        "replicates": 1000,
        "seed": 2026,
        "primary_width": 100,
        "sensitivity_widths": [50, 200],
        "block_counts": expected_blocks,
        "source_sequences": 22,
        "seconds": perf_counter() - started,
        "gpu_forwards": 0,
        "training_updates": 0
    }, f, indent=2)

print("UNCERTAINTY ANALYSIS COMPLETE")
print("Output:", out)
