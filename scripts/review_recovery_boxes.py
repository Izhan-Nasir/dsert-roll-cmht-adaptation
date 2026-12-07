"""Render deterministic validation examples from private frozen outputs on Kaggle."""
import json
import pickle
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from diagnose_recovery import DRIVES, diagnose, overlaps, split_frames
from proposal_recall import bev_polygon
from waymo_vehicle_eval import region_mask


def draw_boxes(ax, boxes, color, label, width):
    for index, box in enumerate(boxes):
        points = bev_polygon(box)
        x, y = np.vstack([points, points[0]]).T
        ax.plot(x, y, color=color, lw=width, label=label if index == 0 else None)


def run(inputs, out):
    receipts = list(inputs.rglob("frozen-target-ap.json"))
    if len(receipts) != 1:
        raise ValueError("Attach DSERT CMHT Frozen Target Predictions v4")
    records = []
    for drive in DRIVES:
        rows = []
        for file in sorted(receipts[0].parent.glob(drive + "-*-frames.pkl")):
            with file.open("rb") as stream:
                rows.extend(pickle.load(stream))
        validation = set(split_frames([r["frame"] for r in rows])["validation"])
        misses = [r for r in rows if r["frame"] in validation and diagnose(r)[0]["miss_without_proposal"]]
        if not misses:
            continue
        indices = np.linspace(0, len(misses)-1, min(3, len(misses)), dtype=int)
        fig, axes = plt.subplots(1, len(indices), figsize=(5*len(indices), 5), squeeze=False)
        for ax, idx in zip(axes[0], indices):
            row = misses[idx]
            truth, pred = row["truth"], row["predictions"]
            g = truth["gt_boxes_livox"]
            g = g[region_mask(g) & (truth["name"] == "Vehicle"), :7]
            p = row["proposal_boxes"][:, :7]
            f = pred["boxes_lidar"]
            eligible = region_mask(f) & (pred["name"] == "Vehicle")
            f, scores = f[eligible, :7], pred["score"][eligible]
            # A final detection may recover a label even without a qualifying proposal.
            candidate_iou = overlaps(g, p).max(axis=1) if len(p) else np.zeros(len(g))
            final_iou = overlaps(g, f).max(axis=1) if len(f) else np.zeros(len(g))
            draw_boxes(ax, p, "0.7", "Top proposals", 0.6)
            draw_boxes(ax, f[scores >= .5], "#246cc3", "Final score ≥ 0.5", 1.1)
            draw_boxes(ax, g, "#cf411e", "Vehicle label", 1.6)
            ax.set(xlabel="Forward (m)", ylabel="Lateral (m)", xlim=(-2, 72), ylim=(-44, 44),
                   title="{} · frame {}".format(drive, row["frame"]), aspect="equal")
            ax.legend(fontsize=8)
            records.append(dict(drive=drive, frame=int(row["frame"]), labels=[
                dict(x=float(box[0]), y=float(box[1]), z=float(box[2]),
                     best_proposal_iou=float(ip), best_final_iou=float(ifinal))
                for box, ip, ifinal in zip(g, candidate_iou, final_iou)]))
        fig.tight_layout()
        fig.savefig(out / (drive+"-validation-boxes.png"), dpi=130)
        plt.close(fig)
    (out / "validation-box-examples.json").write_text(json.dumps(records, indent=2))


if __name__ == "__main__":
    run(Path("/kaggle/input"), Path("/kaggle/working"))
