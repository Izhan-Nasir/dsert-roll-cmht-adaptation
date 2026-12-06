"""Emit one private Kaggle producer notebook from the verified drive plan."""
import json
import sys
from pathlib import Path


def build(drive, group):
    root = Path(__file__).resolve().parents[1]
    notebook = json.loads((root / "notebooks/dsert_cmht_target_raw_plan.ipynb").read_text(encoding="utf-8"))
    plan = json.loads((root / "runs/cmht-target-raw-plan/summary.json").read_text(encoding="utf-8"))
    row = next(r for r in plan["drives"] if r["drive"] == drive)
    if not 1 <= group <= len(row["raw_groups"]):
        raise ValueError("Unknown shard")
    source = (root / "scripts/stage_cmht_shard.py").read_text(encoding="utf-8")
    source = 'import sys\nsys.path.insert(0, "/tmp")\n' + source
    source += "\nstage({!r}, {}, {!r})\n".format(drive, group - 1, row)
    compile(source, "stage_cmht_shard", "exec")
    notebook["cells"][-1].update(id="stage-shard", source=source.splitlines(True))
    return notebook


if __name__ == "__main__":
    print(json.dumps(build(sys.argv[1], int(sys.argv[2]))))
