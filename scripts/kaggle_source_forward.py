"""Run from pinned detection/tools with the restored Python 3.6 detector environment.

python /path/to/kaggle_source_forward.py /mounted/sample /mounted/checkpoint_epoch_20.pth
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from al3d_det.datasets.dsert.dsert_dataset import DSERTTrainingDataset
from al3d_det.models import build_network, load_data_to_gpu
from al3d_utils import common_utils
from al3d_utils.box_utils import boxes_to_corners_3d
from al3d_utils.config_utils import cfg, cfg_from_yaml_file


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def render_bev(points, ground_truth, boxes, scores, labels, path):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    figure, axes = plt.subplots(figsize=(8, 7))
    axes.scatter(points[:, 0], points[:, 1], s=0.3, c="0.55", alpha=0.55)
    for group, color in ((ground_truth, "#168368"), (boxes, "#d44a20")):
        corners = boxes_to_corners_3d(group[:, :7])
        for index, corner in enumerate(corners):
            outline = corner[[0, 1, 2, 3, 0]]
            axes.plot(outline[:, 0], outline[:, 1], color=color, linewidth=1.4)
            if group is boxes:
                name = cfg.CLASS_NAMES[int(labels[index]) - 1]
                axes.annotate("{} {:.2f}".format(name, scores[index]), group[index, :2],
                              xytext=(4, 5), textcoords="offset points", color=color, fontsize=8)
    axes.set(xlabel="Livox x (m)", ylabel="Livox y (m)", title="DSERT-RoLL validation frame 67")
    axes.set_aspect("equal", adjustable="box")
    axes.legend(handles=[Line2D([], [], color="#168368", label="Ground truth"),
                         Line2D([], [], color="#d44a20", label="Prediction")])
    figure.savefig(str(path), dpi=140, bbox_inches="tight")
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sample", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--overlay", action="store_true")
    parser.add_argument("--verify-event", action="store_true")
    args = parser.parse_args()
    out = Path("/kaggle/working")
    sample = args.sample.resolve()
    if not out.is_dir() or not Path("/kaggle/input").is_dir():
        raise RuntimeError("Run inside Kaggle")
    expected = "0f248b0affdc0ff09333bd7c4cc751a2535299abb7491e8acd6340851d7dc034"
    if digest(args.checkpoint) != expected:
        raise ValueError("Checkpoint digest mismatch")
    import random
    random.seed(2026)
    np.random.seed(2026)
    torch.manual_seed(2026)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    cfg_from_yaml_file("cfgs/det_model_cfgs/dsert/ours.yaml", cfg)
    logger = common_utils.create_logger()
    dataset = DSERTTrainingDataset(cfg.DATA_CONFIG, cfg.CLASS_NAMES, str(sample), training=False, logger=logger)
    target = "Clear/2025_04_15_08_25_27/LIDAR_LIVOX_Tilted/0067.npy"
    indices = [i for i, info in enumerate(dataset.infos) if Path(info["sensor"]["livox_path"]).as_posix().endswith(target)]
    if len(indices) != 1:
        raise ValueError("Expected one original frame 67, found {}".format(len(indices)))
    model = build_network(model_cfg=cfg.MODEL, num_class=len(cfg.CLASS_NAMES), dataset=dataset)
    checkpoint = torch.load(str(args.checkpoint), map_location="cpu")
    disk = checkpoint["model_state"]
    state = model.state_dict()
    missing = [k for k, v in state.items() if k not in disk or disk[k].shape != v.shape]
    by_module = {}
    for key in state:
        group = by_module.setdefault(key.split(".")[0], {"expected": 0, "matched": 0})
        group["expected"] += 1
        group["matched"] += int(key in disk and disk[key].shape == state[key].shape)
    coverage = {"missing_or_mismatched": missing, "extra_keys": sorted(set(disk) - set(state)),
                "by_module": by_module,
                "expected_keys": len(state), "epoch": str(checkpoint.get("epoch")),
                "checkpoint_keys": sorted(checkpoint), "has_optimizer": checkpoint.get("optimizer_state") is not None}
    (out / "weight-coverage.json").write_text(json.dumps(coverage, indent=2))
    if missing:
        raise ValueError("Checkpoint coverage incomplete; inspect weight-coverage.json")
    model.load_state_dict({k: disk[k] for k in state}, strict=True)
    del disk, checkpoint, state
    model.cuda().eval()
    def forward(suppress_event=False):
        batch = dataset.collate_batch([dataset[indices[0]]])
        if suppress_event:
            if "camera_2" in batch["images"]:
                raise AssertionError("Suppressed batch contains an event image")
            batch["suppress_event"] = True
        load_data_to_gpu(batch)
        with torch.no_grad():
            predictions, _ = model(batch)
        return tuple(predictions[0][key].detach().cpu()
                     for key in ("pred_boxes", "pred_scores", "pred_labels"))

    boxes, scores, labels = forward()
    if boxes.ndim != 2 or boxes.shape[1] < 7 or boxes.shape[0] != scores.numel() or scores.numel() != labels.numel():
        raise ValueError("Invalid prediction dimensions")
    if not torch.isfinite(boxes).all() or not torch.isfinite(scores).all():
        raise ValueError("Nonfinite source predictions")
    receipt = {"source": target, "checkpoint_sha256": expected, "device": torch.cuda.get_device_name(0),
               "detections": len(scores), "peak_gpu_bytes": torch.cuda.max_memory_allocated(),
               "score_range": [scores.min().item(), scores.max().item()] if len(scores) else []}
    if args.overlay:
        repeated = forward()
        if not all(torch.equal(first, second)
                   for first, second in zip((boxes, scores, labels), repeated)):
            raise ValueError("Repeated default predictions differ on source frame 67")
        info = dataset.infos[indices[0]]
        ground_truth = np.asarray(info["annos"]["gt_boxes_livox"])
        if cfg.DATA_CONFIG.get("INFO_WITH_FAKELIDAR", False):
            raise ValueError("Expected native Livox annotations for the overlay")
        with np.load(Path(dataset.data_path) / info["sensor"]["livox_path"]) as lidar:
            points = np.column_stack([lidar["x"], lidar["y"]])
        render_bev(points, ground_truth, boxes.numpy(), scores.numpy(), labels.numpy(),
                   out / "source-bev.png")
        receipt.update(repeat_exact=True, ground_truth=len(ground_truth), overlay="source-bev.png")
    if args.verify_event:
        from verify_dsert_event_suppression import verify_event_suppression
        receipt["event_control"] = verify_event_suppression(model, dataset, forward)
    (out / "source-forward.json").write_text(json.dumps(receipt, indent=2))
    print("SOURCE_FORWARD " + json.dumps(receipt), flush=True)


if __name__ == "__main__":
    main()
