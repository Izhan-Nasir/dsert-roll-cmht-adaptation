import importlib.util
import os
from pathlib import Path

import numpy as np
import tensorflow as tf
from waymo_open_dataset.metrics.ops import py_metrics_ops

prefix = Path(os.environ["LEGACY_ENV"]).resolve()
assert prefix in Path(tf.__file__).resolve().parents
assert prefix in Path(py_metrics_ops.__file__).resolve().parents
assert tf.__version__ == "2.0.0"
assert callable(py_metrics_ops.detection_metrics)
print("Waymo metric operator load: PASS", py_metrics_ops.__file__)

root = Path(os.environ["DETECTOR_SOURCE"])
spec = importlib.util.spec_from_file_location(
    "pinned_waymo_evaluator",
    str(root / "detection/al3d_det/datasets/dsert/dsert_eval_detection.py"),
)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
box = np.array([[10., 0., 0., 4., 2., 2., 0.]], dtype=np.float32)
label = np.array(["Vehicle"])
prediction = {"boxes_lidar": box.copy(), "name": label, "score": np.ones(1, dtype=np.float32)}
ground_truth = {"gt_boxes_livox": box.copy(), "name": label, "difficulty": np.zeros(1, dtype=np.int8)}
print("Waymo fixture shape:", box.shape, "expected Vehicle LEVEL_1 AP and APH: 1.0")
results = module.WaymoDetectionMetricsEstimator().waymo_evaluation(
    [prediction], [ground_truth], ["Vehicle"], distance_thresh=70, fake_gt_infos=False, fov_flag=False
)
print("Waymo results:", results)
for measure in ("AP", "APH"):
    assert np.isclose(results["OBJECT_TYPE_TYPE_VEHICLE_LEVEL_1/" + measure], 1.0, atol=1e-6)
if os.getenv("RESTORE_MODE") == "1":
    loaded = {row.split()[-1] for row in Path("/proc/self/maps").read_text().splitlines()
              if row.split()[-1].endswith("/metrics_ops.so")}
    print("Mapped restored Waymo operator:", loaded)
    assert len(loaded) == 1 and prefix in Path(loaded.pop()).resolve().parents
print("Pinned Waymo perfect-box match: PASS")
