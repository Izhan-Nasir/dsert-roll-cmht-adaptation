"""Prepare or, with explicit approval, run the pinned detector on frame 67."""
import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

import numpy as np
import torch
import yaml
import al3d_det
from al3d_det.datasets.dsert.dsert_dataset import DSERTTrainingDataset
from al3d_det.models import build_network, load_data_to_gpu
from al3d_utils import common_utils
from al3d_utils.config_utils import cfg, cfg_from_yaml_file

REV = "158d3e1dce94ce804405ffbc2291351231431541"
SEQUENCE = "Clear/2025_04_15_08_25_27"
FRAME = 67
FRAME_FIELDS = {
    "livox_path": "LIDAR_LIVOX_Tilted/0067.npy",
    "radar_path": "RADAR_Tilted/0067.npy",
    "rgb_left_path": "rectified_crop_RGB_L/0067.jpg",
    "thermal_left_path": "rectified_THERMAL_L/0067.png",
    "event_left_path": "rectified_EVENT_L/0067.npz",
}
CAMERAS = {"camera_0": "RGB_L", "camera_1": "Thermal_L", "camera_2": "Event_L"}
CKPT = "0f248b0affdc0ff09333bd7c4cc751a2535299abb7491e8acd6340851d7dc034"
GRID = "4e2c4b3f5b6306a1b20d35c50391c60c7861f572c6b3c209a4908f0888bb6357"
CONFIG = "cfgs/det_model_cfgs/dsert/ours.yaml"


def write_receipt(path, data):
    with path.open("x") as out:
        json.dump(data, out, indent=2, sort_keys=True)
        out.write("\n")


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def prepare(source, private, reference, logger, *, sample=None, interventions=None):
    suppress_event = interventions is not None and interventions.suppress_event
    suppress_radar = interventions is not None and interventions.suppress_radar
    actual = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"]).decode().strip()
    if actual != REV or source not in Path(al3d_det.__file__).resolve().parents:
        raise RuntimeError("Editable detector or Git revision does not match the verified checkout")
    os.chdir(str(source / "detection/tools"))
    cfg_from_yaml_file(CONFIG, cfg)
    cfg.ROOT_DIR = source / "detection"
    cfg.TAG = Path(CONFIG).stem
    cfg.EXP_GROUP_PATH = "det_model_cfgs/dsert"
    for filename in (CONFIG, cfg.DATA_CONFIG["_BASE_CONFIG_"]):
        committed = subprocess.check_output(["git", "-C", str(source), "show",
                                             "HEAD:detection/tools/" + filename])
        if Path(filename).read_bytes() != committed:
            raise ValueError("Configuration differs from pinned checkout: " + filename)
    np.random.seed(1024)  # upstream test.py
    sample = private / "sample" if sample is None else sample
    expected = json.loads(reference.read_text())
    for entry in expected["members"]:
        member = sample / "processed_data" / entry["path"]
        if ((suppress_event and "/rectified_EVENT_L/" in entry["path"]) or
                (suppress_radar and "/RADAR_Tilted/" in entry["path"])):
            if member.exists():
                raise ValueError("Suppressed sensor unexpectedly exists in the input view")
            continue
        if member.stat().st_size != entry["bytes"] or sha256(member) != entry["sha256"]:
            raise ValueError("Input receipt mismatch for " + entry["path"])
    grid_path = sample / "processed_data" / SEQUENCE / "VOXEL_L/0067.npz"
    if suppress_event:
        if grid_path.exists():
            raise ValueError("Event grid unexpectedly exists in suppressed view")
    else:
        with np.load(str(grid_path), allow_pickle=False) as f:
            if hashlib.sha256(f["voxel"].tobytes()).hexdigest() != GRID:
                raise ValueError("Event grid integrity mismatch")
    data = DSERTTrainingDataset(cfg.DATA_CONFIG, cfg.CLASS_NAMES, str(sample), training=False, logger=logger)
    if interventions is not None:
        from overlays.dsert import configure_dataset
        configure_dataset(data, interventions)
    if data.sweep_count != [0, 0] or data.sample_sequence_list != [SEQUENCE]:
        raise ValueError("Expected the pinned single-frame sweep and curated validation sequence")
    matches = [idx for idx, item in enumerate(data.infos)
               if item["sample_idx"] == FRAME and all(
                   item["sensor"].get(key) == SEQUENCE + "/" + name for key, name in FRAME_FIELDS.items())]
    if len(matches) != 1:
        raise ValueError("Expected one annotation matching the original ID and all five paths")
    index = matches[0]
    item = data[index]
    batch = data.collate_batch([item])
    if batch["batch_size"] != 1 or int(batch["frame_id"][0]) != FRAME:
        raise ValueError("Unexpected batched frame")
    active_cameras = {key: value for key, value in CAMERAS.items() if not (suppress_event and key == "camera_2")}
    if any(set(batch[key]) != set(active_cameras) for key in ("images", "intrinsic", "extrinsic", "image_shape")):
        raise ValueError("One or more camera inputs or calibrations are absent")
    calibration = data.infos[index]["calibration"]
    for camera, channel in active_cameras.items():
        if not np.array_equal(batch["intrinsic"][camera][0], calibration[channel]["intrinsic"]):
            raise ValueError("Camera intrinsic changed during collation")
        if not np.array_equal(batch["extrinsic"][camera][0], calibration["Livox"][channel]):
            raise ValueError("Camera extrinsic changed during collation")
    for key in ("points", "points_radar"):
        if ((key != "points_radar" or not suppress_radar) and not batch[key].size
                or not np.isfinite(batch[key]).all()):
            raise ValueError("Invalid point tensor " + key)
    if not all(np.isfinite(v).all() for v in batch["images"].values()):
        raise ValueError("Invalid image or event tensor")
    if suppress_radar and (batch["points_radar"].shape != (0, 5)
                           or any(key in batch for key in ("voxels_radar", "voxel_coords_radar", "voxel_num_points_radar"))):
        raise ValueError("Radar samples, sentinels or voxels reached the input batch")
    input_hashes = {}
    for key in ("points", "points_radar", "gt_boxes"):
        if key in batch:
            input_hashes[key] = hashlib.sha256(batch[key].tobytes()).hexdigest()
    for key in ("images", "intrinsic", "extrinsic", "image_shape"):
        for camera, value in batch[key].items():
            input_hashes[key + "." + camera] = hashlib.sha256(value.tobytes()).hexdigest()
    def describe(value):
        return dict(shape=list(value.shape), dtype=str(value.dtype),
                    finite=bool(np.isfinite(value).all()))

    tensors = {key: describe(batch[key]) for key in ("points", "points_radar", "gt_boxes")}
    for key in ("images", "intrinsic", "extrinsic", "image_shape"):
        tensors.update({key + "." + cam: describe(value) for cam, value in batch[key].items()})
    if not all(item["finite"] for item in tensors.values()):
        raise ValueError("Nonfinite calibrated input")
    receipt = {
        "tensor_checks": tensors,
        "ground_truth_raw_count": len(data.infos[index]["annos"]["gt_boxes_livox"]),
        "ground_truth_processed_count": int(batch["gt_boxes"].shape[1]),
        "input_hashes": input_hashes,
        "upstream": actual, "detector": str(source), "config": CONFIG,
        "config_sha256": sha256(Path(CONFIG)),
        "base_config_sha256": sha256(Path(cfg.DATA_CONFIG["_BASE_CONFIG_"])),
        "annotation_count": len(data.infos), "selected_annotation_index": index,
        "original_frame": FRAME, "sequence": SEQUENCE, "batch_size": 1,
        "input_shapes": {key: list(batch[key].shape) for key in ("points", "points_radar")},
        "camera_shapes": {key: list(batch["images"][key].shape) for key in active_cameras},
    }
    return data, batch, receipt


def coverage(model, path, out):
    if path.stat().st_size != 1418450503 or sha256(path) != CKPT:
        raise ValueError("Checkpoint size or hash differs from verified receipt")
    checkpoint = torch.load(str(path), map_location="cpu")
    weights = checkpoint["model_state"]
    state = model.state_dict()
    grouped = defaultdict(lambda: defaultdict(list))
    matched = {}
    blocking = []
    for key in sorted(set(weights) | set(state)):
        group = ".".join(key.split(".")[:2])
        if key.startswith(("lidar.roi_head.crossattention_head.", "lidar.roi_head.crossattention_pointhead.")):
            group = ".".join(key.split(".")[:3])
        if key not in state:
            grouped[group]["unexpected"].append(key)
        elif key not in weights:
            bookkeeping = key == "lidar.global_step" or key.endswith(".num_batches_tracked")
            grouped[group]["missing_bookkeeping" if bookkeeping else "missing"].append(key)
            if not bookkeeping:
                blocking.append(key)
        elif not torch.is_tensor(weights[key]) or state[key].shape != weights[key].shape:
            grouped[group]["shape_mismatch"].append({
                "key": key, "expected": list(state[key].shape),
                "actual": list(weights[key].shape) if torch.is_tensor(weights[key]) else None,
            })
            blocking.append(key)
        else:
            grouped[group]["matched"].append(key)
            matched[key] = weights[key]
    receipt = dict(checkpoint_keys=sorted(checkpoint), epoch=checkpoint.get("epoch"),
                   optimizer_state_present=checkpoint.get("optimizer_state") is not None,
                   by_component=grouped, matched=len(matched), expected=len(state), blocking=blocking,
                   parameter_count=sum(t.numel() for t in model.parameters()),
                   sha256=CKPT)
    write_receipt(out / "checkpoint-coverage.json", receipt)
    if blocking:
        raise RuntimeError("Unexplained checkpoint gaps. See checkpoint-coverage.json")
    # Same exact-name/shape merge as test.py's upstream loader, with a coverage gate.
    state.update(matched)
    model.load_state_dict(state, strict=True)


def forward(model, batch, out):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    free, total = torch.cuda.mem_get_info()
    print("GPU baseline free/total bytes:", free, total, flush=True)
    print("Stage: transfer model to CUDA", flush=True)
    model.cuda().eval()
    if any(p.dtype != torch.float32 for p in model.parameters()):
        raise ValueError("Expected FP32 model parameters")
    proposals = {}

    def observe_rois(_, inputs, output):
        for key in ("rois", "roi_scores", "roi_labels"):
            proposals[key] = output[key].detach()

    hook = model.lidar.roi_head.register_forward_hook(observe_rois)
    try:
        with torch.no_grad():
            print("Stage: transfer inputs to CUDA", flush=True)
            load_data_to_gpu(batch)
            torch.cuda.synchronize()
            setup_peak_reserved = torch.cuda.max_memory_reserved()
            torch.cuda.reset_peak_memory_stats()
            started = time.perf_counter()
            print("Stage: single detector forward", flush=True)
            predictions, _ = model(batch)
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - started
    except RuntimeError:
        print("CUDA allocated/reserved peaks at failure:",
              torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved(), flush=True)
        raise
    finally:
        hook.remove()
    if len(predictions) != 1 or set(proposals) != {"rois", "roi_scores", "roi_labels"}:
        raise ValueError("Expected one prediction record and first-stage proposals")
    pred = predictions[0]
    boxes, scores, labels = (pred[k] for k in ("pred_boxes", "pred_scores", "pred_labels"))
    rois, roi_scores, roi_labels = (proposals[k] for k in ("rois", "roi_scores", "roi_labels"))
    valid = (rois[..., 3:6] > 0).all(dim=-1)
    if (boxes.ndim != 2 or boxes.shape[-1] < 7 or scores.shape != labels.shape
            or scores.ndim != 1 or len(scores) != len(boxes)
            or rois.ndim != 3 or rois.shape[0] != 1 or rois.shape[-1] < 7
            or roi_scores.shape != rois.shape[:2] or roi_labels.shape != roi_scores.shape):
        raise ValueError("Unexpected prediction or proposal shapes")
    if not all(torch.isfinite(x).all().item() for x in (boxes, scores, labels, rois, roi_scores, roi_labels)):
        raise ValueError("Nonfinite prediction or proposal")
    if ((scores < 0) | (scores > 1)).any() or ((labels < 1) | (labels > len(cfg.CLASS_NAMES))).any():
        raise ValueError("Invalid final confidences or class IDs")
    if ((roi_labels[valid] < 1) | (roi_labels[valid] > len(cfg.CLASS_NAMES))).any():
        raise ValueError("Invalid proposal class IDs")
    np.savez_compressed(str(out / "private-outputs.npz"),
                        **{k: pred[k].detach().cpu().numpy() for k in ("pred_boxes", "pred_scores", "pred_labels")},
                        **{k: x.cpu().numpy() for k, x in proposals.items()})
    results = [dict(class_name=cfg.CLASS_NAMES[label - 1], confidence=score,
                    dimensions_lwh=box[3:6])
               for box, score, label in zip(boxes.tolist(), scores.tolist(), labels.tolist())]
    artifact = out / "private-outputs.npz"
    write_receipt(out / "forward.json", dict(
        detections=results, final_shapes={k: list(pred[k].shape) for k in ("pred_boxes", "pred_scores", "pred_labels")},
        finite_outputs=True, finite_proposals=True, roi_score_shape=list(roi_scores.shape),
        roi_label_shape=list(roi_labels.shape), artifact_bytes=artifact.stat().st_size, artifact_sha256=sha256(artifact),
        gpu_memory_used_after_bytes=total - torch.cuda.mem_get_info()[0],
        software=dict(torch=torch.__version__, cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version()),
        frame=FRAME, count=len(scores), classes={cfg.CLASS_NAMES[int(label)-1]: int((labels == label).sum())
                                                 for label in labels.unique().tolist()},
        proposal_shape=list(rois.shape), proposal_count=int(valid.sum()), elapsed_seconds=elapsed,
        gpu=torch.cuda.get_device_name(0), initial_free_bytes=free, total_bytes=total,
        peak_allocated_bytes=torch.cuda.max_memory_allocated(), peak_reserved_bytes=torch.cuda.max_memory_reserved(),
        setup_peak_reserved_bytes=setup_peak_reserved,
        dtype="FP32", autocast=False, tf32=False,
    ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("inputs", "coverage", "forward"), default="inputs")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    out = args.output.expanduser().resolve()
    private = Path.home() / "dsert-build/private-source-smoke-20261206-v1"
    if private not in out.parents:
        parser.error("Output must be beneath the private input directory")
    out.mkdir(mode=0o700)
    ref = Path(__file__).resolve().parents[2] / "runs/source-smoke-input/summary.json"
    logger = common_utils.create_logger(rank=0)
    with torch.no_grad():
        dataset, batch, receipt = prepare(Path(os.environ["DETECTOR_SOURCE"]).resolve(), private, ref, logger)
        write_receipt(out / "inputs.json", receipt)
        with (out / "resolved-config.yaml").open("x") as config_file:
            yaml.safe_dump(json.loads(json.dumps(cfg, default=str)), config_file, sort_keys=False)
        print(json.dumps(receipt), flush=True)
        if args.mode != "inputs":
            model = build_network(cfg.MODEL, len(cfg.CLASS_NAMES), dataset)
            coverage(model, private / "checkpoint_epoch_20.pth", out)
            if args.mode == "forward":
                try:
                    forward(model, batch, out)
                except RuntimeError:
                    if torch.cuda.is_initialized():
                        print("Failure GPU peaks allocated/reserved:",
                              torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved(), flush=True)
                    raise
