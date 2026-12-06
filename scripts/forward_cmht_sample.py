"""Run frozen CMHT sample inference inside the restored detector environment."""
import json
import os
import pickle
import tempfile
from pathlib import Path

import numpy as np
import torch
from al3d_det.datasets.dsert.dsert_dataset import DSERTTrainingDataset
from al3d_det.models import load_data_to_gpu
from cmht_thermal import prepare_thermal


def prepare_dataset(converted, cfg, logger):
    root = Path(tempfile.mkdtemp(prefix="cmht-sample-loader-"))
    records = json.loads((converted / "target-conversion.json").read_text())
    split = root / "ImageSets/final/val.txt"
    split.parent.mkdir(parents=True)
    split.write_text("".join(row["drive"] + "\n" for row in records))
    for row in records:
        drive = row["drive"]
        source = converted / "processed_data" / drive
        dest = root / "processed_data" / drive
        dest.mkdir(parents=True)
        info = json.loads((source / "info.json").read_text())
        for relative in info["sensor"].values():
            name = Path(relative).name
            os.symlink(str(source / name), str(dest / name))
        info["pose"] = np.asarray(info["pose"], dtype=np.float32)
        for fields in info["calibration"].values():
            for key, value in fields.items():
                fields[key] = np.asarray(value)
        anno = info["annos"]
        anno["gt_boxes_livox"] = np.asarray(anno["gt_boxes_livox"], dtype=np.float32).reshape(-1, 7)
        anno["name"] = np.asarray(anno["name"], dtype=str)
        with (dest / "label.pkl").open("wb") as stream:
            pickle.dump({"info": [info], "meta": {}}, stream, protocol=4)
    return DSERTTrainingDataset(cfg.DATA_CONFIG, cfg.CLASS_NAMES, str(root), training=False, logger=logger)


def run_samples(model, dataset, out):
    result = []
    dataset.suppress_event = True
    for idx, info in enumerate(dataset.infos):
        drive = info["sequence_name"]
        dataset.suppress_radar = drive != "dusk_clear_0"
        batch = dataset.collate_batch([prepare_thermal(dataset[idx])])
        if "camera_2" in batch["images"] or (dataset.suppress_radar and len(batch["points_radar"])):
            raise ValueError("Unexpected suppressed sensor on " + drive)
        load_data_to_gpu(batch)
        batch.update(suppress_event=True, suppress_radar=dataset.suppress_radar)
        with torch.no_grad():
            predictions, _ = model(batch)
        pred = predictions[0]
        boxes, scores, labels = [pred[k].detach().cpu().numpy()
                                 for k in ("pred_boxes", "pred_scores", "pred_labels")]
        if not np.isfinite(boxes).all() or not np.isfinite(scores).all():
            raise ValueError("Nonfinite predictions on " + drive)
        result.append(dict(drive=drive, frame=info["original_frame"], boxes=boxes.tolist(),
                           scores=scores.tolist(), labels=labels.tolist()))
        print("TARGET_FORWARD", drive, info["original_frame"], len(scores), flush=True)
    if len(set(row["drive"] for row in result)) != 4:
        raise ValueError("Missing target drive")
    (out / "target-sample-predictions.json").write_text(json.dumps(result))
