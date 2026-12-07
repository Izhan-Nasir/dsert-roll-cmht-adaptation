"""Build the private one-shard GPU parameter inventory and gradient probe."""
import ast
import json
from pathlib import Path

from build_target_shard_forward import build as build_frozen


def build():
    notebook = build_frozen(with_scoring=False)
    driver = notebook["cells"][-2]
    source = "".join(driver["source"])
    start = source.index("    for i, receipt in enumerate(receipts):")
    end = source.index("\nmain()", start)
    source = source[:start] + """    from inventory_recovery_capacity import inventory, check_training_path
    try:
        if len(receipts) != 1 or dataset.drive != "night_rain_1":
            raise ValueError("Attach only CMHT night rain 1 Shard 1 for the capacity probe")
        report = inventory(model)
        report["checkpoint_sha256"] = expected
        (out/"capacity-inventory.json").write_text(json.dumps(report, indent=2))
        print("CAPACITY_INVENTORY", report["candidate_count"], report["candidate_percent"], flush=True)
        split_path, = Path("/kaggle/input").rglob("recovery-split.json")
        report["gradient_probe"] = check_training_path(model, dataset, json.loads(split_path.read_text()), report)
        (out/"capacity-inventory.json").write_text(json.dumps(report, indent=2))
        print("CAPACITY_GRADIENT_PROBE", json.dumps(report["gradient_probe"]), flush=True)
    finally:
        dataset.close()
""" + source[end:]
    ast.parse(source.split("\n", 1)[1], feature_version=(3, 6))
    driver["source"] = source.splitlines(True)
    body = Path(__file__).with_name("inventory_recovery_capacity.py").read_text()
    ast.parse(body, feature_version=(3, 6))
    notebook["cells"].insert(-2, dict(id="capacity-inventory", cell_type="code", metadata={}, outputs=[],
                                      execution_count=None,
                                      source=["%%writefile /tmp/inventory_recovery_capacity.py\n"] + body.splitlines(True)))
    return notebook


if __name__ == "__main__":
    print(json.dumps(build(), indent=1))
