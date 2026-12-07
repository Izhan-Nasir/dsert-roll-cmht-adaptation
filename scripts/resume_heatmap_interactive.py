"""Paste into one cell in the live heatmap editor after the FrameView error."""
from pathlib import Path
import shutil
import subprocess

folder = Path("/kaggle/working/heatmap/development")
if not (folder / "training-state.pt").is_file():
    raise FileNotFoundError("Checkpoint missing. Keep the session open and inspect its outputs.")

module = Path("/tmp/recovery_development.py")
source = module.read_text()
if "self.class_names = shard.class_names" not in source:
    anchor = "        self.shard = shard\n"
    if source.count(anchor) != 1:
        raise ValueError("Unexpected FrameView definition")
    module.write_text(source.replace(anchor, anchor + "        self.class_names = shard.class_names\n"))

# The failed setup cell already supplied the mounted inputs and pinned runtime.
python = str(prefix / "bin/python")
subprocess.run([python, "/tmp/dsert_source_forward.py", str(sample), str(weights)],
               cwd=root/"source/detection/tools", env=env, check=True)
shutil.copyfile(root/"source/detection/al3d_det/datasets/dsert/dsert_eval_detection.py",
                "/tmp/upstream_eval.py")
subprocess.run([python, "/tmp/score_recovery_development.py",
                str(mounted("frozen-target-ap.json").parent), str(mounted("recovery-split.json")), str(folder)],
               cwd="/tmp", env=dict(env, CUDA_VISIBLE_DEVICES=""), check=True)
