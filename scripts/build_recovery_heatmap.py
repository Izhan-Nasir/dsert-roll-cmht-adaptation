"""Build the offline proposal-head development experiment."""
import ast
import json
from pathlib import Path

from build_target_shard_forward import build as build_frozen


def build():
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
    driver["source"] = source.splitlines(True)
    ast.parse(source.split("\n", 1)[1], feature_version=(3, 6))
    runtime["source"] += """
import shutil
shutil.copyfile(root/"source/detection/al3d_det/datasets/dsert/dsert_eval_detection.py", "/tmp/upstream_eval.py")
folder = Path("/kaggle/working/heatmap/development")
subprocess.run([str(prefix/"bin/python"), "/tmp/score_recovery_development.py",
                str(mounted("frozen-target-ap.json").parent), str(mounted("recovery-split.json")), str(folder)],
               cwd="/tmp", env=dict(env, CUDA_VISIBLE_DEVICES=""), check=True)
""".splitlines(True)
    helpers = []
    for name in ("recovery_heatmap", "recovery_development", "cmht_adaptation", "train_cmht_fold",
                 "score_cmht_adapted", "waymo_vehicle_eval", "proposal_recall", "diagnose_recovery",
                 "score_recovery_development"):
        source = Path(__file__).with_name(name + ".py").read_text(encoding="utf-8")
        ast.parse(source, feature_version=(3, 6))
        helpers.append(dict(id=name, cell_type="code", metadata={}, outputs=[], execution_count=None,
                            source=["%%writefile /tmp/"+name+".py\n"] + source.splitlines(True)))
    notebook["cells"] = notebook["cells"][:-2] + helpers + [driver, runtime]
    return notebook


if __name__ == "__main__":
    print(json.dumps(build()))
