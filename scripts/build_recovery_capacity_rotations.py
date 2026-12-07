"""Build one private notebook for the four locked capacity rotations."""
import ast
import json
from pathlib import Path

from build_recovery_heatmap import build as build_fit


DRIVES = {"night_rain_2": 647, "dusk_clear_0": 3377, "night_rain_0": 3108, "night_rain_1": 1864}


def cell(code, name):
    ast.parse(code)
    return dict(id=name, cell_type="code", source=code.splitlines(True), metadata={},
                outputs=[], execution_count=None)


def build():
    notebook = build_fit("capacity", refit=True)
    driver, runtime = notebook["cells"][-2:]
    source = "".join(driver["source"]).replace("import argparse\n", "import argparse\nimport os\n", 1)
    fit = "train_fold(model, shards, 'capacity', 'night_rain_2', out, capacity=capacity)"
    if source.count(fit) != 1:
        raise ValueError("Unexpected refit driver")
    source = source.replace(fit, "train_fold(model, shards, 'capacity', os.environ['CMHT_HOLDOUT'], out, capacity=capacity)")
    ast.parse(source.split("\n", 1)[1], feature_version=(3, 6))
    driver["source"] = source.splitlines(True)
    runtime_source = "".join(runtime["source"])
    setup, launch = runtime_source.split('subprocess.run([str(prefix/"bin/python"), "/tmp/dsert_source_forward.py"', 1)
    notebook["cells"][-1] = cell(setup, "restore-runtime")
    for drive in DRIVES:
        run = ('subprocess.run([str(prefix/"bin/python"), "/tmp/dsert_source_forward.py"' + launch)
        run = run.replace('env=env, check=True)', 'env=dict(env, CMHT_HOLDOUT=drive), check=True)', 1)
        run = run.replace('Path("/kaggle/working/capacity/night_rain_2")', 'Path("/kaggle/working/capacity") / drive')
        run = run.replace('"capacity", "night_rain_2",', '"capacity", drive,')
        notebook["cells"].append(cell("drive = " + repr(drive) + "\nprint('CAPACITY_ROTATION', drive, flush=True)\n" + run,
                                      drive.replace("_", "-")))
    root = Path(__file__).resolve().parents[1]
    heatmap = {}
    for drive in DRIVES:
        receipt = ("heatmap-night-rain-2-v2/adapted-target-ap.json" if drive == "night_rain_2"
                   else "heatmap-rotations-v2/" + drive + ".json")
        heatmap[drive] = json.loads((root/"runs"/receipt).read_text())["vehicle_ap"]
    summary = """import json
drives = {!r}
heatmap = {!r}
out = Path("/kaggle/working")
rows = []
for drive, expected in drives.items():
    row = json.loads((out/"capacity"/drive/"adapted-target-ap.json").read_text())
    if (row["drive"], row["method"], row["frame_count"]) != (drive, "capacity", expected):
        raise ValueError("Unexpected score receipt for " + drive)
    row["heatmap_vehicle_ap"] = heatmap[drive]
    row["capacity_minus_heatmap_points"] = 100*(row["vehicle_ap"] - heatmap[drive])
    rows.append(row)
summary = dict(frame_count=sum(row["frame_count"] for row in rows), drives=rows,
               mean_recovery_points=sum(row["recovery_points"] for row in rows)/len(rows),
               mean_capacity_minus_heatmap_points=sum(row["capacity_minus_heatmap_points"] for row in rows)/len(rows))
(out/"capacity-rotations-summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
print("CAPACITY_ROTATIONS_COMPLETE", summary["frame_count"], summary["mean_recovery_points"], flush=True)
""".format(DRIVES, heatmap)
    notebook["cells"].append(cell(summary, "summarize-rotations"))
    return notebook


if __name__ == "__main__":
    print(json.dumps(build(), indent=1))
