"""Build the offline proposal-head development experiment."""
import ast
import json
from pathlib import Path

from build_target_shard_forward import build as build_frozen


def build(method="heatmap", refit=False):
    if method not in ("heatmap", "geometry", "capacity"):
        raise ValueError("Unknown development recipe")
    if refit and method != "capacity":
        raise ValueError("Refit requires the selected capacity recipe")
    notebook = build_frozen(with_scoring=False)
    driver, runtime = notebook["cells"][-2:]
    source = "".join(driver["source"])
    start = source.index("    for i, receipt in enumerate(receipts):")
    end = source.index("\nmain()", start)
    source = source[:start] + """    from train_cmht_fold import train_fold
    import hashlib
    split_path, = Path("/kaggle/input").rglob("recovery-split.json")
    split = json.loads(split_path.read_text())
    print("RECOVERY_SPLIT_SHA256", hashlib.sha256(split_path.read_bytes()).hexdigest(), flush=True)
    shards = [dataset]
    try:
        for receipt in receipts[1:]:
            shards.append(CMHTShardDataset(receipt, cfg, logger))
        train_fold(model, shards, "heatmap", "development", out, recovery_split=split)
    finally:
        for shard in shards:
            shard.close()
""" + source[end:]
    source = source.replace('train_fold(model, shards, "heatmap",', 'train_fold(model, shards, ' + repr(method) + ',')
    if method in ("geometry", "capacity"):
        source = source.replace("    from train_cmht_fold import train_fold", """    from inventory_recovery_capacity import inventory
    capacity = inventory(model)
    (out/"capacity-inventory.json").write_text(json.dumps(capacity, indent=2))
    from train_cmht_fold import train_fold""")
    if method == "capacity":
        receipt = Path(__file__).resolve().parents[1] / "runs/recovery-capacity-v3/capacity-inventory.json"
        verified = json.loads(receipt.read_text())
        locked = {key: verified[key] for key in ("topology_sha256", "candidate_count", "candidate_tensors")}
        source = source.replace('    (out/"capacity-inventory.json")', """    locked = {!r}
    if any(capacity[key] != value for key, value in locked.items()):
        raise ValueError("Capacity selection differs from the successful probe")
    (out/"capacity-inventory.json")""".format(locked))
        source = source.replace("recovery_split=split)", "recovery_split=split, capacity=capacity)")
    if refit:
        start = source.index("    import hashlib\n    split_path")
        end = source.index("    shards = [dataset]", start)
        source = source[:start] + source[end:]
        source = source.replace("'capacity', \"development\", out, recovery_split=split, capacity=capacity",
                                "'capacity', 'night_rain_2', out, capacity=capacity")
    driver["source"] = source.splitlines(True)
    ast.parse(source.split("\n", 1)[1], feature_version=(3, 6))
    if method in ("heatmap", "capacity"):
        scoring = """
import shutil
shutil.copyfile(root/"source/detection/al3d_det/datasets/dsert/dsert_eval_detection.py", "/tmp/upstream_eval.py")
folder = Path("/kaggle/working/heatmap/development")
subprocess.run([str(prefix/"bin/python"), "/tmp/score_recovery_development.py",
                str(mounted("frozen-target-ap.json").parent), str(mounted("recovery-split.json")), str(folder)],
               cwd="/tmp", env=dict(env, CUDA_VISIBLE_DEVICES=""), check=True)
"""
        if refit:
            scoring = """
import shutil
shutil.copyfile(root/"source/detection/al3d_det/datasets/dsert/dsert_eval_detection.py", "/tmp/upstream_eval.py")
folder = Path("/kaggle/working/capacity/night_rain_2")
subprocess.run([str(prefix/"bin/python"), "/tmp/score_cmht_adapted.py",
                str(mounted("frozen-target-ap.json").parent), str(folder), "capacity", "night_rain_2",
                str(folder/"adapted-target-ap.json")], cwd="/tmp", env=dict(env, CUDA_VISIBLE_DEVICES=""), check=True)
"""
        runtime["source"] += scoring.replace("/heatmap/development", "/" + method + "/development").splitlines(True)
    else:
        runtime["source"] += ['print("GEOMETRY_PREDICTIONS_SAVED", "/kaggle/working/geometry/development", flush=True)\n']
    helpers = []
    names = ["recovery_heatmap", "recovery_development", "cmht_adaptation", "train_cmht_fold"]
    if method in ("geometry", "capacity"):
        names.append("inventory_recovery_capacity")
    if method in ("heatmap", "capacity"):
        names.extend(["score_cmht_adapted", "waymo_vehicle_eval", "proposal_recall",
                      "diagnose_recovery", "score_recovery_development"])
    for name in names:
        source = Path(__file__).with_name(name + ".py").read_text(encoding="utf-8")
        ast.parse(source, feature_version=(3, 6))
        helpers.append(dict(id=name, cell_type="code", metadata={}, outputs=[], execution_count=None,
                            source=["%%writefile /tmp/"+name+".py\n"] + source.splitlines(True)))
    notebook["cells"] = notebook["cells"][:-2] + helpers + [driver, runtime]
    return notebook


if __name__ == "__main__":
    print(json.dumps(build()))
