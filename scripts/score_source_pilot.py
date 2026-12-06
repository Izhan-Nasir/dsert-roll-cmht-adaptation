"""Score the approved validation manifest with the frozen five-input model."""
import json
from pathlib import Path

import numpy as np
from waymo_vehicle_eval import evaluate


def score_pilot(model, dataset, sample, out, control="S5", score=True):
    import hashlib
    import os
    import pickle
    import torch
    from al3d_det.models import load_data_to_gpu

    if control not in ("S5", "SE", "SER"):
        raise ValueError("Unknown source control")
    dataset.suppress_event = control != "S5"
    dataset.suppress_radar = control == "SER"
    out.mkdir(exist_ok=True)

    manifest = (sample / "pilot_manifest.json").read_bytes()
    if hashlib.sha256(manifest).hexdigest() != "b7098079146c92ee6b8001dd1e161fc3ae31975c73cfedaf3e2a250b2b84a674":
        raise ValueError("Pilot manifest digest mismatch")
    wanted = [p for w in json.loads(manifest)["windows"] for p, _ in w["files"]
              if Path(p).parent.name == "LIDAR_LIVOX_Tilted"]
    index = {}
    for i, info in enumerate(dataset.infos):
        key = "/".join(Path(info["sensor"]["livox_path"]).parts[-4:])
        if key in index:
            raise ValueError("Duplicate source path " + key)
        index[key] = i
    if len(set(wanted)) != 352 or len(wanted) != 352 or not set(wanted).issubset(index):
        raise ValueError("Pilot membership mismatch")
    predicted, truth = [], []
    saved = out / "pilot-frames.pkl"
    if saved.exists():
        with saved.open("rb") as stream:
            keys, predicted, truth = pickle.load(stream)
        if keys != wanted[:len(keys)] or len(keys) != len(predicted) or len(keys) != len(truth):
            raise ValueError("Saved frame checkpoint does not match the pilot")
        print("RESUME_SOURCE", control, len(keys), flush=True)
    classes = np.asarray(dataset.class_names)
    start = len(predicted)
    for n, key in enumerate(wanted[start:], start + 1):
        i = index[key]
        batch = dataset.collate_batch([dataset[i]])
        if dataset.suppress_event and "camera_2" in batch["images"]:
            raise ValueError("Unexpected event input on " + key)
        if dataset.suppress_radar and len(batch["points_radar"]):
            raise ValueError("Unexpected radar returns on " + key)
        load_data_to_gpu(batch)
        batch.update(suppress_event=dataset.suppress_event, suppress_radar=dataset.suppress_radar)
        with torch.no_grad():
            results, _ = model(batch)
        pred = results[0]
        labels = pred["pred_labels"].detach().cpu().numpy()
        if np.any((labels < 1) | (labels > len(classes))):
            raise ValueError("Unexpected class on " + key)
        predicted.append(dict(boxes_lidar=pred["pred_boxes"].detach().cpu().numpy(),
                              name=classes[labels - 1], score=pred["pred_scores"].detach().cpu().numpy()))
        ann = dataset.infos[i]["annos"]
        truth.append({k: ann[k] for k in ("gt_boxes_livox", "name")})
        if n % 16 == 0:
            partial = out / "pilot-frames.tmp"
            with partial.open("wb") as stream:
                pickle.dump((wanted[:n], predicted, truth), stream, protocol=4)
            os.replace(str(partial), str(out / "pilot-frames.pkl"))
            print("FROZEN_SOURCE_FRAMES", n, flush=True)
    if not score:
        return
    # Some callers score in a separate step after the detector process has exited.
    import subprocess
    import sys
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    subprocess.run([sys.executable, __file__, str(out), control], check=True, env=env)


if __name__ == "__main__":
    import pickle
    import sys
    from al3d_det.datasets.dsert.dsert_eval_detection import WaymoDetectionMetricsEstimator

    out = Path(sys.argv[1])
    with (out / "pilot-frames.pkl").open("rb") as stream:
        keys, predictions, truths = pickle.load(stream)
    assert len(keys) == len(set(keys)) == len(predictions) == len(truths) == 352
    result = evaluate(WaymoDetectionMetricsEstimator(iou_overrides={"Vehicle": 0.5}), predictions, truths)
    result["source_control"] = sys.argv[2]
    (out / "frozen-source-ap.json").write_text(json.dumps(result, indent=2))
    print("FROZEN_SOURCE_AP", json.dumps(result), flush=True)
