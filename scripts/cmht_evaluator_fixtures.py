"""Synthetic checks of proposed scoring inputs using the pinned Waymo operator."""
import importlib.util
import json
import os
from pathlib import Path
import sys

import numpy as np
import tensorflow as tf
from waymo_open_dataset.metrics.ops import py_metrics_ops

from convert_cmht_geometry import region_mask


def metric_config():
    source = Path(os.environ["DETECTOR_SOURCE"])
    path = source / "detection/al3d_det/datasets/dsert/dsert_eval_detection.py"
    spec = importlib.util.spec_from_file_location("pinned_waymo", str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.WaymoDetectionMetricsEstimator().build_config().SerializeToString()


def frame(frame_id, gt, preds, difficulty=None, density=None):
    return dict(id=frame_id, gt=np.asarray(gt, dtype=np.float64).reshape(-1, 7),
                pred=np.asarray(preds, dtype=np.float64).reshape(-1, 7),
                original_difficulty=difficulty, original_density=density)


def resampled(blocks):
    # Independent IDs for repeated copies of the same block and its empty-prediction frames.
    return [dict(item, id=index) for index, item in enumerate(item for block in blocks for item in block)]


def evaluate(frames, config):
    retained = {
        kind: [(item["id"], item[kind][region_mask(item[kind])]) for item in frames]
        for kind in ("gt", "pred")
    }
    counts = {kind: [len(box) for _, box in grouped] for kind, grouped in retained.items()}
    if not sum(counts["gt"]):
        return dict(status="unestimable", gt_counts=counts["gt"], prediction_counts=counts["pred"])
    def arrays(kind):
        groups = retained[kind]
        boxes = np.concatenate([boxes for _, boxes in groups]).astype(np.float32)
        ids = np.concatenate([np.full(len(boxes), i, dtype=np.int64) for i, boxes in groups])
        return boxes, ids
    gt, gt_ids = arrays("gt")
    pd, pd_ids = arrays("pred")
    # Upstream wrapper maps raw difficulty=0 to native difficulty=1.
    # Call the exact same native operator/config to avoid wrapper pd_score.max()
    # on empty arrays. Level-1 Vehicle is the second class's first level.
    n_gt, n_pd = len(gt), len(pd)
    result = py_metrics_ops.detection_metrics(
        pd, np.ones(n_pd,np.uint8), np.ones(n_pd,np.float32), pd_ids, np.zeros(n_pd,bool),
        gt, np.ones(n_gt,np.uint8), gt_ids, np.ones(n_gt,np.uint8), config,
    )
    from waymo_open_dataset.metrics.python import config_util_py
    from waymo_open_dataset.protos import metrics_pb2
    names = config_util_py.get_breakdown_names_from_config(metrics_pb2.Config.FromString(config))
    idx = names.index("OBJECT_TYPE_TYPE_VEHICLE_LEVEL_1")
    raw = float(result[0].numpy()[idx])
    return dict(status="estimable", raw_ap=raw, ap_points=100*raw, gt_counts=counts["gt"],
                prediction_counts=counts["pred"], gt_ids=gt_ids.tolist(), prediction_ids=pd_ids.tolist(),
                original_difficulties=[item["original_difficulty"] for item in frames],
                original_point_counts=[item["original_density"] for item in frames])


def box(x, y=0.):
    return [x, y, 0., 4., 2., 2., 0.]


if __name__ == "__main__":
    assert tf.__version__ == "2.0.0"
    config = metric_config()
    normal = box(20.)
    empty = frame(12,[normal],[],2,0)
    perfect = frame(11,[normal],[normal],0,150)
    no_gt = dict(empty, gt=np.empty((0,7)), pred=np.array([normal]))
    theta = np.deg2rad(35.)
    boundary = np.array([box(70.),box(70.000001),box(10.,10*np.tan(theta)),
                         box(10.,-10*np.tan(theta)),box(10.,10*np.tan(theta+1e-7)),
                         box(10.,-10*np.tan(theta+1e-7))])
    mask = region_mask(boundary).tolist()
    assert mask == [True, False, True, True, False, False]
    edge = evaluate([frame(14,boundary,boundary)],config)
    assert edge["gt_counts"] == edge["prediction_counts"] == [3]
    results = dict(zero_predictions=evaluate([empty],config), zero_gt=evaluate([no_gt],config),
                   boundary_mask=mask, symmetric_masks=edge,
                   original_difficulty_and_density=evaluate([perfect,dict(perfect,id=13,original_difficulty=2,
                                                                         original_density=0)],config),
                   bootstrap_copies=evaluate(resampled([[perfect,empty],[perfect,empty]]),config))
    assert results["zero_predictions"]["raw_ap"] == 0.
    assert results["zero_gt"]["status"] == "unestimable"
    assert np.isclose(results["original_difficulty_and_density"]["raw_ap"],1.)
    repeated=results["bootstrap_copies"]
    assert repeated["gt_ids"] == [0,1,2,3] and repeated["prediction_ids"] == [0,2]
    assert repeated["gt_counts"] == [1]*4 and repeated["prediction_counts"] == [1,0,1,0]
    assert 0 < repeated["raw_ap"] < 1
    Path(sys.argv[1]).write_text(json.dumps(results,indent=2)+"\n")
