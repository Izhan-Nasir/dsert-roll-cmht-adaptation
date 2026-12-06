"""Generate a single-shard prediction notebook using the validated source environment."""
import ast
import json
from pathlib import Path


def build():
    root = Path(__file__).resolve().parents[1]
    notebook = json.loads((root / "notebooks/dsert_cmht_target_forward.ipynb").read_text(encoding="utf-8"))
    driver, runtime = notebook["cells"][-2:]
    source = "".join(driver["source"]).replace(
        "from forward_cmht_sample import prepare_dataset, run_samples",
        "from cmht_shard_dataset import CMHTShardDataset\n    from run_target_shard import run_shard"
    ).replace("    dataset = prepare_dataset(sample, cfg, logger)", """    receipts = sorted(Path("/kaggle/input").rglob("shard.json"))
    if not receipts:
        raise ValueError("Attach the verified CMHT shards")
    keys = [(r["drive"], r["group"]) for r in (json.loads(p.read_text()) for p in receipts)]
    if len(keys) != len(set(keys)):
        raise ValueError("Duplicate shard attachment")
    dataset = CMHTShardDataset(receipts[0], cfg, logger)"""
    ).replace("    run_samples(model, dataset, out)", """    for i, receipt in enumerate(receipts):
        if i:
            dataset = CMHTShardDataset(receipt, cfg, logger)
        try:
            run_shard(model, dataset, out)
        finally:
            dataset.close()""")
    driver["source"] = source.splitlines(True)
    runtime["source"] = [s.replace('mounted("target-conversion.json").parent', 'Path("/kaggle/input")')
                         for s in runtime["source"]]
    audit = (root / "scripts/kaggle_cmht_audit.py").read_text(encoding="utf-8")
    nodes = [n for n in ast.parse(audit).body if isinstance(n, ast.FunctionDef)
             and n.name in ("member_index", "read_cloud", "summarize") or
             isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name) and n.targets[0].id == "MODES"]
    pcd = "import re\nimport numpy as np\nfrom pathlib import PurePosixPath\n" + "\n\n".join(
        ast.get_source_segment(audit, n) for n in nodes)
    cells = []
    for name in ("cmht_pcd", "cmht_thermal", "cmht_shard_dataset", "run_target_shard"):
        body = pcd if name == "cmht_pcd" else (root / "scripts" / (name + ".py")).read_text(encoding="utf-8")
        ast.parse(body, feature_version=(3, 6))
        cells.append(dict(id=name, cell_type="code", metadata={}, outputs=[], execution_count=None,
                          source=["%%writefile /tmp/" + name + ".py\n"] + body.splitlines(True)))
    notebook["cells"] = cells + [driver, runtime]
    return notebook


if __name__ == "__main__":
    print(json.dumps(build()))
