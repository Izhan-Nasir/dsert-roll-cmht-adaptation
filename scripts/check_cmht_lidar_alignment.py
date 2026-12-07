"""Compare native LiDAR returns, native boxes and frozen detections on night_rain_0."""
from contextlib import ExitStack
import json
import pickle
import zipfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from cmht_pcd import member_index, read_cloud
from diagnose_recovery import overlaps, split_frames
from waymo_vehicle_eval import region_mask


DRIVE = "night_rain_0"
VEHICLES = {"Car", "Truck", "Van", "Bus", "LongVehicle"}
SIGNS = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])


def select_examples(rows):
    frames = [row["frame"] for row in rows]
    if len(frames) != 3108 or sorted(set(frames)) != frames or any(r["drive"] != DRIVE for r in rows):
        raise ValueError("Unexpected night_rain_0 frame list")
    split = split_frames(frames)
    membership = {i: partition for partition, ids in split.items() for i in ids}
    pools = {"validation_missed": [], "train_detected": []}
    for row in rows:
        partition = membership[row["frame"]]
        if partition == "buffer":
            continue
        truth = row["truth"]
        boxes = truth["gt_boxes_livox"]
        indices = np.flatnonzero(region_mask(boxes) & (truth["name"] == "Vehicle"))
        if not len(indices):
            continue
        pred = row["predictions"]
        detected = pred["boxes_lidar"]
        detected = detected[(pred["name"] == "Vehicle") & region_mask(detected), :7]
        iou = overlaps(boxes[indices, :7], detected)
        # Select unambiguous one-label controls and poor-overlap missed labels.
        # This threshold identifies illustrative historical cases only.
        best = iou.max(axis=1) if len(detected) else np.zeros(len(indices))
        choices = np.flatnonzero(best < .50) if partition == "validation" else (
            np.flatnonzero(best >= .50) if len(indices) == 1 else [])
        if len(choices):
            j = choices[0]
            group = "validation_missed" if partition == "validation" else "train_detected"
            pools[group].append((row, int(indices[j]), float(best[j])))
    examples = []
    for name, pool in pools.items():
        if not pool:
            raise ValueError("No eligible examples in " + name)
        positions = np.linspace(0, len(pool)-1, min(3, len(pool)), dtype=int)
        examples.extend((name, *pool[i]) for i in positions)
    return examples, {group: len(pool) for group, pool in pools.items()}


def native_box(obj):
    p = obj["psr"]
    coords = [np.array([p[key][axis] for axis in "xyz"], dtype=float)
              for key in ("position", "scale", "rotation")]
    if not np.isfinite(coords).all() or np.min(coords[1]) <= 0:
        raise ValueError("Invalid native label")
    return coords


def cuboid(xyz, size, angles):
    rotation = Rotation.from_euler("ZYX", angles[::-1])
    return rotation.apply(SIGNS * size / 2) + xyz, rotation


def draw_outline(ax, corners, axes, color, style, label):
    xy = corners[:, axes]
    hull = xy[ConvexHull(xy).vertices]
    hull = np.vstack([hull, hull[0]])
    ax.plot(*hull.T, color=color, ls=style, lw=1.6, label=label)


def inspect_example(group, row, index, best_iou, archive, streams, out):
    frame = int(row["frame"])
    objects = json.loads(archive.read(streams["label"][frame]))
    objects = [obj for obj in objects if obj["obj_type"] in VEHICLES | {"Pedestrian"}]
    original = [native_box(obj) for obj in objects]
    converted = np.array([[*p, *s, a[2]] for p, s, a in original], dtype=np.float32)
    names = ["Vehicle" if obj["obj_type"] in VEHICLES else "Pedestrian" for obj in objects]
    if not (np.array_equal(converted, row["truth"]["gt_boxes_livox"]) and
            np.array_equal(names, row["truth"]["name"])):
        raise ValueError("Native labels differ from cached truth at frame {}".format(frame))
    points, _ = read_cloud(archive.read(streams["lidar"][frame]))
    points = points[:, :3]
    xyz, size, angles = original[index]
    corners, rot = cuboid(xyz, size, angles)
    upright, yaw = cuboid(xyz, size, [0., 0., angles[2]])
    local = points - xyz
    native_points = np.all(np.abs(rot.inv().apply(local)) <= size/2, axis=1)
    yaw_points = np.all(np.abs(yaw.inv().apply(local)) <= size/2, axis=1)
    proposals = row["proposal_boxes"][:, :7]
    proposal = None
    if len(proposals):
        ious = overlaps(converted[index:index+1], proposals)[0]
        # Resolve equally overlapping boxes by the closest 3D center.
        which = np.lexsort((np.linalg.norm(proposals[:,:3]-xyz, axis=1), -ious))[0]
        box = proposals[which]
        proposal, _ = cuboid(box[:3], box[3:6], [0., 0., box[6]])
    span = max(np.linalg.norm(size)/2 + 3, 6)
    crop = (np.abs(local[:, 0]) <= span) & (np.abs(local[:, 1]) <= span)
    fig, axs = plt.subplots(1, 2, figsize=(10, 5))
    for ax, axes, labels in zip(axs, ((0, 1), (0, 2)), (("Forward", "Lateral"), ("Forward", "Vertical"))):
        ax.scatter(*points[crop][:,axes].T, s=2, c="0.65", rasterized=True, label="LiDAR")
        ax.scatter(*points[native_points][:,axes].T, s=5, c="#0c617c", label="Inside native box")
        draw_outline(ax, corners, axes, "#cb4c25", "-", "Native label")
        draw_outline(ax, upright, axes, "#6957a3", "--", "Scored yaw-only box")
        if proposal is not None:
            draw_outline(ax, proposal, axes, "#2b8547", ":", "Closest-overlap proposal")
        cy = xyz[axes[1]]
        ax.set(xlim=(xyz[0]-span, xyz[0]+span), ylim=(cy-span, cy+span),
               xlabel=labels[0]+" (m)", ylabel=labels[1]+" (m)", aspect="equal")
    axs[0].legend(fontsize=7)
    fig.suptitle("{}  |  frame {}  |  {}  |  {} LiDAR returns in label".format(
        DRIVE, frame, group.replace("_", " "), native_points.sum()))
    fig.tight_layout()
    filename = "{}-{}.png".format(group, frame)
    fig.savefig(out / filename, dpi=110)
    plt.close(fig)
    return dict(group=group, frame=frame, label_index=index, label_type=objects[index]["obj_type"],
                horizontal_range_m=float(np.hypot(*xyz[:2])), best_final_vehicle_iou=best_iou,
                native_roll_pitch_rad=angles[:2].tolist(), points_inside_native=int(native_points.sum()),
                points_inside_upright=int(yaw_points.sum()), finite_lidar_points=len(points), figure=filename,
                best_proposal_iou=None if proposal is None else float(ious[which]))


def run(inputs, out):
    frozen, = inputs.rglob("frozen-target-ap.json")
    rows = []
    archives = {}
    for group in (1, 2):
        with (frozen.parent / "{}-{}-frames.pkl".format(DRIVE, group)).open("rb") as stream:
            rows.extend(pickle.load(stream))
        path, = inputs.rglob("{}-{}.zip".format(DRIVE, group))
        archives[group] = path
    examples, pools = select_examples(rows)
    records = []
    with ExitStack() as stack:
        lookup = {}
        for group, path in archives.items():
            receipt = json.loads((path.parent/"shard.json").read_text())
            z = stack.enter_context(zipfile.ZipFile(path))
            _, streams = member_index(z)
            if (receipt["drive"] != DRIVE or receipt["group"] != group or
                    sorted(streams["lidar"]) != receipt["frame_ids"] or sorted(streams["label"]) != receipt["frame_ids"]):
                raise ValueError("Shard membership differs from receipt")
            for frame in receipt["frame_ids"]:
                if frame in lookup:
                    raise ValueError("Duplicate frame across shards")
                lookup[frame] = z, streams
        if sorted(lookup) != [r["frame"] for r in rows]:
            raise ValueError("Frozen and raw memberships differ")
        for group, row, index, iou in examples:
            record = inspect_example(group, row, index, iou, *lookup[row["frame"]], out)
            records.append(record)
            print("LIDAR_ALIGNMENT_EXAMPLE", json.dumps(record), flush=True)
    (out/"alignment-audit.json").write_text(json.dumps(dict(drive=DRIVE, eligible_case_frames=pools,
        selection="First, middle and last eligible case frames in each pool",
        interpretation="Descriptive point support; counts depend on visibility, range and ground returns. "
                       "Training-window controls differ in time. Same-frame overlays alone cannot verify synchronization.",
        examples=records), indent=2, allow_nan=False))


if __name__ == "__main__":
    run(Path("/kaggle/input"), Path("/kaggle/working"))
