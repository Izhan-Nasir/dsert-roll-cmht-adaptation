"""Audit the frozen eligible Vehicle population after separate label acquisition."""
import argparse
from collections import Counter
import json
from pathlib import Path
import zlib

import numpy as np

from convert_cmht_geometry import CLASSES, SAMPLES, box_arrays, region_mask


def audit(drive, manifest_root, label_root):
    base = manifest_root / drive
    ids = set(json.loads((base / "frame-ids.json").read_text())["eligible"])
    manifest = json.loads((base / "manifest.json").read_text())
    visited, displacements, rpy, tilted_frames = set(), [], [], set()
    classes, region_classes = Counter(), Counter()
    ranges, azimuths, empty_vehicle_gt = [], [], []
    removal = Counter()
    corners_all = []
    in_region_tilt = Counter()
    for idx, entries in manifest["frames"]:
        if idx not in ids:
            continue
        name, _, expected_size, crc = next(row[1:] for row in entries if row[0] == "label")
        payload = (label_root / drive / Path(name).name).read_bytes()
        if len(payload) != expected_size or zlib.crc32(payload) != crc:
            raise ValueError("Label ZIP receipt mismatch: {} {}".format(drive, idx))
        frame_objects = json.loads(payload)
        all_boxes, _, _ = box_arrays(frame_objects)
        mask = region_mask(all_boxes)
        classes.update(obj["obj_type"] for obj in frame_objects)
        region_classes.update(obj["obj_type"] for obj, keep in zip(frame_objects,mask) if keep)
        vehicle = np.array([CLASSES.get(obj["obj_type"]) == "Vehicle" for obj in frame_objects],dtype=bool)
        if not (mask & vehicle).any():
            empty_vehicle_gt.append(idx)
        centers = all_boxes[vehicle,:2]
        radius = np.hypot(centers[:,0],centers[:,1])
        angle = np.arctan2(centers[:,1],centers[:,0])
        forward_ok = centers[:,0]>=0
        radius_ok = radius <= np.nextafter(70.,np.inf)
        azimuth_ok = np.abs(angle) <= np.nextafter(np.deg2rad(35.),np.inf)
        removal.update(dict(behind=int((~forward_ok).sum()),
                            range_over_70=int((~radius_ok).sum()),
                            outside_azimuth=int((~azimuth_ok).sum()),
                            removed_union=int((~(forward_ok & radius_ok & azimuth_ok)).sum()),
                            inside=int((forward_ok & radius_ok & azimuth_ok).sum())))
        if not np.array_equal(mask[vehicle],forward_ok & radius_ok & azimuth_ok):
            raise ValueError("Inconsistent region rules")
        ranges.extend(np.linalg.norm(centers,axis=1))
        azimuths.extend(np.degrees(np.arctan2(centers[:,1],centers[:,0])))
        objects = [obj for obj, keep in zip(frame_objects,vehicle) if keep]
        _, full, yaw = box_arrays(objects)
        for obj, corners, yaw_corners, inside in zip(objects, full, yaw, mask[vehicle]):
            angles = [obj["psr"]["rotation"][axis] for axis in "xyz"]
            rpy.append(angles)
            delta=np.linalg.norm(corners-yaw_corners,axis=1)
            corners_all.extend(delta)
            displacements.append(float(delta.max()))
            if inside:
                in_region_tilt["vehicles"] += 1
                in_region_tilt["tilted"] += int(max(abs(angles[0]),abs(angles[1]))>1e-6)
            if max(abs(angles[0]),abs(angles[1])) > 1e-6:
                tilted_frames.add(idx)
        visited.add(idx)
    assert visited == ids
    angles = np.array(rpy).reshape(-1,3)
    tilted=int((np.abs(angles[:,:2])>1e-6).any(1).sum())
    return dict(eligible_frames=len(visited), vehicles=len(angles),
                vehicle_region_rules_nonexclusive=dict(removal),
                in_region_tilt_counts=dict(in_region_tilt),
                tilt_prevalence=tilted/len(angles) if len(angles) else None,
                zero_in_region_vehicle_gt_frames=len(empty_vehicle_gt),
                original_class_counts=dict(classes), inside_region_class_counts=dict(region_classes),
                outside_region_class_counts=dict(classes-region_classes),
                vehicle_range_percentiles_m=np.percentile(ranges,[0,25,50,75,100]).tolist() if ranges else [],
                vehicle_azimuth_percentiles_deg=np.percentile(azimuths,[0,25,50,75,100]).tolist() if azimuths else [],
                empty_in_region_vehicle_gt_frame_ids=empty_vehicle_gt,
                tilted_vehicle_boxes=tilted,
                tilted_frame_ids=sorted(tilted_frames),
                roll_pitch_yaw_percentiles_rad=np.percentile(angles,[0,25,50,75,100],axis=0).tolist() if len(angles) else [],
                yaw_displacement_percentile_levels=[50,95,99,100],
                per_box_max_corner_displacement_m=np.percentile(displacements,[50,95,99,100]).tolist() if displacements else [],
                all_corner_displacement_m=np.percentile(corners_all,[50,95,99,100]).tolist() if corners_all else [])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest_root",type=Path)
    parser.add_argument("label_root",type=Path)
    parser.add_argument("private_output",type=Path)
    args=parser.parse_args()
    result={drive:audit(drive,args.manifest_root,args.label_root) for drive in SAMPLES}
    with args.private_output.open("x") as out:
        json.dump(result,out,indent=2)
