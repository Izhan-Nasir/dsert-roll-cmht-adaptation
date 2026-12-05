"""Compare suppression receipts and write metadata without exporting private arrays."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("directories", type=Path, nargs=3)
parser.add_argument("evidence", type=Path)
args = parser.parse_args()
states = ("S5", "SE", "SER")
files = ("audit.json", "inputs.json", "checkpoint-coverage.json", "resolved-config.yaml",
         "file-access.json", "execution.json")
records, inputs, audits = {}, {}, {}
for state, folder in zip(states, args.directories):
    for name in files:
        (args.evidence / (state + "-" + name)).write_bytes((folder / name).read_bytes())
    record = json.loads((folder / "forward.json").read_text())
    artifact = folder / "private-outputs.npz"
    assert hashlib.sha256(artifact.read_bytes()).hexdigest() == record["artifact_sha256"]
    with np.load(str(artifact), allow_pickle=False) as data:
        assert all(np.isfinite(data[k]).all() for k in data.files)
    records[state] = record
    inputs[state] = json.loads((folder / "inputs.json").read_text())
    audits[state] = json.loads((folder / "audit.json").read_text())
    public = {key: value for key, value in record.items() if key != "detections"}
    (args.evidence / (state + "-summary.json")).write_text(json.dumps(public, indent=2, sort_keys=True) + "\n")

(args.evidence / "SE-density-fixture.json").write_bytes((args.directories[1] / "density-fixture.json").read_bytes())
for key in ("upstream", "original_frame", "sequence", "batch_size", "config_sha256", "base_config_sha256"):
    assert len({inputs[state][key] for state in states}) == 1, key
assert len({audit["state_before"] for audit in audits.values()}) == 1
for before, after, ignored in (("S5", "SE", "camera_2"), ("SE", "SER", "points_radar")):
    old, new = [inputs[state]["input_hashes"] for state in (before, after)]
    assert all(new[k] == old[k] for k in old if ignored not in k), (before, after)
    if after == "SE":
        assert all(ignored not in k for k in new)
    else:
        assert inputs[after]["input_shapes"]["points_radar"] == [0, 5]

report, failures = {}, []
for i, pair in enumerate(("S5_vs_SE", "SE_vs_SER")):
    data = {}
    with np.load(str(args.directories[i] / "private-outputs.npz"), allow_pickle=False) as left, \
         np.load(str(args.directories[i+1] / "private-outputs.npz"), allow_pickle=False) as right:
        for key in ("rois", "roi_scores", "roi_labels"):
            a, b = left[key], right[key]
            result = dict(left_shape=list(a.shape), right_shape=list(b.shape))
            exact = np.array_equal(a, b)
            result["exact"] = bool(exact)
            if a.shape != b.shape:
                result["within_tolerance"] = False
            elif key == "roi_labels":
                result["within_tolerance"] = bool(exact)
            else:
                delta = np.abs(a.astype(np.float64) - b.astype(np.float64))
                denominator = np.abs(a.astype(np.float64))
                relative = delta[denominator != 0] / denominator[denominator != 0]
                result["max_abs_diff"] = float(delta.max()) if delta.size else 0.
                result["max_relative_diff"] = None if np.any((denominator == 0) & (delta != 0)) else (
                    float(relative.max()) if relative.size else 0.)
                result["within_tolerance"] = bool(np.allclose(b, a, rtol=1e-5, atol=1e-6))
            data[key] = result
            if i == 0 and not result["within_tolerance"]:
                failures.append(key)
    report[pair] = data
    report[pair]["valid_counts"] = [records[state]["proposal_count"] for state in states[i:i+2]]
    if i == 0 and report[pair]["valid_counts"][0] != report[pair]["valid_counts"][1]:
        failures.append("proposal_count")
report["event_proposal_check"] = "FAIL" if failures else "PASS"
report["failures"] = failures
(args.evidence / "proposal-comparisons.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
print(json.dumps(report, sort_keys=True))
assert not failures
