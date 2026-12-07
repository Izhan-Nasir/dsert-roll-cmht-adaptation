"""Generate a held-out fitting notebook; execution requires the frozen target receipt."""
import ast
import json
import sys
from pathlib import Path

from build_target_shard_forward import build as build_frozen


def build(method, drive):
    drives = ("dusk_clear_0", "night_rain_0", "night_rain_1", "night_rain_2")
    if method not in ("A3", "A4", "heatmap") or drive not in drives:
        raise ValueError("Unknown fold")
    notebook = build_frozen(with_scoring=False)
    driver, runtime = notebook["cells"][-2:]
    lines = "".join(driver["source"])
    begin = lines.index("    for i, receipt in enumerate(receipts):")
    end = lines.index("\nmain()", begin)
    replacement = """    from train_cmht_fold import train_fold
    frozen_files = list(Path("/kaggle/input").rglob("frozen-target-ap.json"))
    if len(frozen_files) != 1:
        raise ValueError("Attach the sealed frozen target results")
    frozen = json.loads(frozen_files[0].read_text())
    expected = {"dusk_clear_0":3377, "night_rain_0":3108, "night_rain_1":1864, "night_rain_2":647}
    if {r["drive"]: r["frame_count"] for r in frozen} != expected:
        raise ValueError("Frozen results do not cover the four eligible drives")
    shards = [dataset]
    try:
        for receipt in receipts[1:]:
            shards.append(CMHTShardDataset(receipt, cfg, logger))
        train_fold(model, shards, METHOD, HOLDOUT, out)
    finally:
        for shard in shards:
            shard.close()
"""
    lines = lines[:begin] + replacement.replace("METHOD", repr(method)).replace("HOLDOUT", repr(drive)) + lines[end:]
    driver["source"] = lines.splitlines(True)
    helpers = []
    modules = ["cmht_adaptation", "train_cmht_fold", "waymo_vehicle_eval", "score_cmht_adapted"]
    if method == "heatmap":
        modules.extend(["recovery_heatmap", "proposal_recall", "diagnose_recovery"])
    for name in modules:
        src = (Path(__file__).resolve().parent / (name + ".py")).read_text(encoding="utf-8")
        ast.parse(src, feature_version=(3, 6))
        helpers.append(dict(id=name, cell_type="code", metadata={}, outputs=[], execution_count=None,
                            source=["%%writefile /tmp/" + name + ".py\n"] + src.splitlines(True)))
    ast.parse(lines.split("\n", 1)[1], feature_version=(3, 6))
    scoring = """
import shutil
shutil.copyfile(root/"source/detection/al3d_det/datasets/dsert/dsert_eval_detection.py", "/tmp/upstream_eval.py")
fold = Path("/kaggle/working") / {method!r} / {drive!r}
frozen = mounted("frozen-target-ap.json").parent
subprocess.run([str(prefix/"bin/python"), "/tmp/score_cmht_adapted.py", str(frozen),
                str(fold), {method!r}, {drive!r}, str(fold/"adapted-target-ap.json")],
               cwd="/tmp", env=dict(env, CUDA_VISIBLE_DEVICES=""), check=True)
""".format(method=method, drive=drive)
    runtime["source"] += scoring.splitlines(True)
    notebook["cells"] = notebook["cells"][:-2] + helpers + [driver, runtime]
    return notebook


if __name__ == "__main__":
    print(json.dumps(build(*sys.argv[1:])))
