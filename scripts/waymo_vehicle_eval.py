"""Apply the study's common Vehicle region and call the pinned Waymo evaluator."""
import numpy as np


def region_mask(boxes):
    x, y = boxes[:, 0], boxes[:, 1]
    return (np.hypot(x, y) <= 70.0) & (np.abs(np.arctan2(y, x)) <= np.deg2rad(35.0))


def evaluate(estimator, predictions, ground_truth):
    """Return AP on the Waymo 0–1 scale and the number of retained observations."""
    if len(predictions) != len(ground_truth):
        raise ValueError("Prediction and ground-truth frame counts differ")
    pd, gt = [], []
    for predicted, truth in zip(predictions, ground_truth):
        pb, gb = (np.asarray(item[key], dtype=np.float32)
                  for item, key in ((predicted, "boxes_lidar"), (truth, "gt_boxes_livox")))
        if any(b.ndim != 2 or b.shape[1] < 7 or not np.isfinite(b[:, :7]).all() for b in (pb, gb)):
            raise ValueError("Expected finite [N, >=7] boxes")
        pm = region_mask(pb) & (np.asarray(predicted["name"]) == "Vehicle")
        gm = region_mask(gb) & (np.asarray(truth["name"]) == "Vehicle")
        scores = np.asarray(predicted["score"], dtype=np.float32)[pm]
        if not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)):
            raise ValueError("Vehicle scores must be finite and normalized")
        pd.append({"boxes_lidar": pb[pm, :7], "score": scores,
                   "name": np.repeat("Vehicle", pm.sum())})
        gt.append({"gt_boxes_livox": gb[gm, :7], "difficulty": np.zeros(gm.sum(), dtype=np.int32),
                   "name": np.repeat("Vehicle", gm.sum())})
    n_pd = sum(len(frame["name"]) for frame in pd)
    n_gt = sum(len(frame["name"]) for frame in gt)
    if not n_gt:
        ap = None
    elif not n_pd:
        ap = 0.0
    else:
        report = estimator.waymo_evaluation(
            pd, gt, ["Vehicle"], distance_thresh=70.0, fake_gt_infos=False, fov_flag=False
        )
        ap = float(report["OBJECT_TYPE_TYPE_VEHICLE_LEVEL_1/AP"][0])
        if not np.isfinite(ap) or not -1e-5 <= ap <= 1 + 1e-5:
            raise ValueError("Invalid range for Waymo Vehicle AP: {}".format(ap))
        ap = float(np.clip(ap, 0.0, 1.0))
    return {"vehicle_ap": ap, "frame_count": len(gt), "predicted_boxes": n_pd, "gt_boxes": n_gt}
