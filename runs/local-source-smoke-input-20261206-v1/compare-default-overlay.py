"""Compare private outputs from independently executed baseline and default overlay."""
import argparse
import json
from pathlib import Path

import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("baseline", type=Path)
parser.add_argument("default_overlay", type=Path)
args = parser.parse_args()
baseline, overlay = args.baseline.resolve(), args.default_overlay.resolve()
if baseline == overlay:
    raise ValueError("Expected two independent runs")
for filename, keys in (
    ("inputs.json", ("upstream", "sequence", "original_frame", "config_sha256",
                     "base_config_sha256", "batch_size", "input_hashes")),
    ("checkpoint-coverage.json", ("sha256", "matched", "expected", "blocking", "by_component", "parameter_count")),
    ("forward.json", ("dtype", "autocast", "tf32")),
):
    lhs, rhs = [json.loads((directory / filename).read_text()) for directory in (baseline, overlay)]
    for key in keys:
        if lhs[key] != rhs[key]:
            raise ValueError("Parity setup mismatch: " + key)

with np.load(str(baseline / "private-outputs.npz"), allow_pickle=False) as reference, \
     np.load(str(overlay / "private-outputs.npz"), allow_pickle=False) as candidate:
    keys = {"pred_boxes", "pred_scores", "pred_labels", "rois", "roi_scores", "roi_labels"}
    if set(reference.files) != keys or set(candidate.files) != keys:
        raise ValueError("Expected complete final detections and first-stage proposals")
    report = {}
    failures = []
    for key in sorted(keys):
        a, b = reference[key], candidate[key]
        if a.shape != b.shape or a.dtype != b.dtype:
            raise ValueError("Output shape or dtype mismatch: " + key)
        if not np.isfinite(a).all() or not np.isfinite(b).all():
            raise ValueError("Nonfinite output: " + key)
        exact = np.array_equal(a, b)
        item = {"shape": list(a.shape), "exact": bool(exact)}
        if key.endswith("_labels"):
            item["within_tolerance"] = bool(exact)
        else:
            delta = np.abs(a.astype(np.float64) - b.astype(np.float64))
            absolute = np.abs(a.astype(np.float64))
            nonzero = absolute != 0
            zero_reference_difference = bool(np.any(delta[~nonzero] != 0))
            relative = delta[nonzero] / absolute[nonzero]
            item.update(max_abs_diff=float(delta.max()) if delta.size else 0.,
                        max_relative_diff=None if zero_reference_difference else (
                            float(relative.max()) if relative.size else 0.),
                        nonzero_difference_at_zero_reference=zero_reference_difference)
            try:
                # Retain the originally prescribed operation and tolerances.
                np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-6, err_msg=key)
                item["within_tolerance"] = True
            except AssertionError:
                item["within_tolerance"] = False
        report[key] = item
        if not item["within_tolerance"]:
            failures.append(key)
print(json.dumps({"default_overlay_parity": "FAIL" if failures else "PASS",
                  "failed_fields": failures, "fields": report}, sort_keys=True))
if failures:
    raise SystemExit(1)
