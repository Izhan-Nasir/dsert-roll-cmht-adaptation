"""Save keyed frozen predictions, eligible labels and ranked proposals for one shard."""
import os
import pickle

import numpy as np
import torch
from al3d_det.models import load_data_to_gpu


def run_shard(model, dataset, out):
    rows = []
    output = out / ("{}-{}-frames.pkl".format(dataset.drive, dataset.group))
    if output.is_file():
        with output.open("rb") as stream:
            rows = pickle.load(stream)
        if [r["frame"] for r in rows] != dataset.frame_ids[:len(rows)]:
            raise ValueError("Partial target output belongs to different frames")
    classes = np.asarray(dataset.class_names)
    for idx in range(len(rows), len(dataset)):
        batch = dataset.collate_batch([dataset[idx]])
        if "camera_2" in batch["images"] or (dataset.suppress_radar and len(batch["points_radar"])):
            raise ValueError("Unexpected suppressed input")
        load_data_to_gpu(batch)
        batch.update(suppress_event=True, suppress_radar=dataset.suppress_radar)
        with torch.no_grad():
            predictions, _ = model(batch)
        pred = predictions[0]
        boxes, labels, scores = [pred[k].detach().cpu().numpy()
                                 for k in ("pred_boxes", "pred_labels", "pred_scores")]
        rois = batch["rois"][0].detach().cpu().numpy()
        roi_scores = batch["roi_scores"][0].detach().cpu().numpy()
        if not all(np.isfinite(v).all() for v in (boxes, scores, rois, roi_scores)):
            raise ValueError("Nonfinite target prediction or proposal")
        if np.any((labels < 1) | (labels > len(classes))):
            raise ValueError("Invalid target prediction class")
        valid = np.flatnonzero((rois[:, 3:6] > 0).all(axis=1))
        ranked = valid[np.argsort(-roi_scores[valid], kind="mergesort")[:100]]
        info = dataset.infos[idx]
        rows.append(dict(drive=dataset.drive, frame=info["original_frame"],
                         predictions=dict(name=classes[labels-1], boxes_lidar=boxes, score=scores),
                         truth=info["annos"], proposal_boxes=rois[ranked], proposal_scores=roi_scores[ranked]))
        if len(rows) % 32 == 0 or len(rows) == len(dataset):
            tmp = output.with_suffix(".tmp")
            with tmp.open("wb") as stream:
                pickle.dump(rows, stream, protocol=4)
            os.replace(str(tmp), str(output))
            print("TARGET_FRAMES", dataset.drive, len(rows), len(dataset), flush=True)
