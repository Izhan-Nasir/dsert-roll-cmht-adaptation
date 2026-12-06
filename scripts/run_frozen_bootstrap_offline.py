"""Run the bootstrap with the same private evaluator used for frozen target AP."""
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

archive, = Path("/kaggle/input").rglob("legacy-environment.tar.gz")
root = Path("/tmp/dsert-build")
prefix, cuda = root / "env", root / "cuda-11.1"
evaluator = root / "source/detection/al3d_det/datasets/dsert/dsert_eval_detection.py"
if not (prefix / "bin/python").is_file() or not evaluator.is_file():
    root.mkdir(exist_ok=True)
    subprocess.run(["tar", "-xzf", str(archive), "-C", str(root)], check=True)
env = dict(os.environ, CUDA_VISIBLE_DEVICES="", CUDA_HOME=str(cuda),
           PATH=f"{prefix}/bin:{cuda}/bin:" + os.environ["PATH"],
           LD_LIBRARY_PATH=f"{cuda}/lib64:{prefix}/lib:" + os.getenv("LD_LIBRARY_PATH", ""),
           TF_NUM_INTEROP_THREADS="2", TF_NUM_INTRAOP_THREADS="2", OMP_NUM_THREADS="2")
with tempfile.TemporaryDirectory(prefix="frozen-bootstrap-") as work:
    work = Path(work)
    shutil.copyfile(evaluator, work / "upstream_eval.py")
    for name in ("waymo_vehicle_eval.py", "bootstrap_frozen.py"):
        shutil.copyfile(Path("/tmp") / name, work / name)
    subprocess.run([str(prefix / "bin/python"), str(work / "bootstrap_frozen.py")],
                   cwd=work, env=env, check=True)
