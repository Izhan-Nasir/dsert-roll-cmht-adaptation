"""Convert approved CMHT samples to a private, DSERT-loader-compatible layout."""
import argparse
import ast
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import pickle

import cv2
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from kaggle_cmht_audit import SIGNS, cuboids, project, image_panel, bev_panel, read_cloud, summarize

CLASSES = {name: "Vehicle" for name in ("Car", "Truck", "Van", "Bus", "LongVehicle")}
CLASSES["Pedestrian"] = "Pedestrian"
SAMPLES = {"dusk_clear_0": (90, 3064, 4928), "night_rain_0": (0, 1878, 4576),
           "night_rain_1": (0, 952, 2047), "night_rain_2": (0, 326, 668)}
SENSOR_DIRS = {"label": "label", "lidar": "lidar", "radar": "radar",
               "rgb": "camera/front", "ir": "camera/ir"}


def vector(value):
    return np.array([value[key] for key in "xyz"], dtype=np.float64)


def rotation(angles):
    x, y, z = angles
    cx, cy, cz = np.cos(angles)
    sx, sy, sz = np.sin(angles)
    rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return rz @ ry @ rx


def box_arrays(objects):
    parsed = []
    for obj in objects:
        psr = obj["psr"]
        center, size, angles = (vector(psr[key]) for key in ("position", "scale", "rotation"))
        if not np.isfinite([center, size, angles]).all() or np.any(size <= 0):
            raise ValueError("Invalid cuboid")
        parsed.append((center, size, angles))
    boxes = np.array([np.r_[center, size, angles[2]] for center, size, angles in parsed]).reshape(-1, 7)
    full = [SIGNS * size @ rotation(angles).T + center for center, size, angles in parsed]
    yaw = [SIGNS * size @ rotation([0, 0, angles[2]]).T + center for center, size, angles in parsed]
    return boxes, full, yaw


def region_mask(boxes):
    x, y = boxes[:, 0], boxes[:, 1]
    # Tolerate only double-precision representation error on the inclusive boundary.
    return ((x >= 0) & (np.hypot(x, y) <= np.nextafter(70., np.inf))
            & (np.abs(np.arctan2(y, x)) <= np.nextafter(np.deg2rad(35.), np.inf)))


def convert_cloud(array, name, path):
    values = np.empty(len(array), dtype=[(key, "<f4") for key in ("x", "y", "z", name)])
    for idx, key in enumerate(values.dtype.names):
        values[key] = array[:, idx]
    np.save(str(path), values, allow_pickle=False)


def camera_payload(image, path):
    pixels = cv2.imdecode(np.frombuffer(image, np.uint8), cv2.IMREAD_UNCHANGED)
    if pixels is None:
        raise ValueError("Decode failed")
    if pixels.ndim == 2:
        # The upstream collator requires HWC. Preserve every scalar and its bit depth.
        pixels = np.repeat(pixels[..., None], 3, axis=2)
        if not cv2.imwrite(str(path), pixels):
            raise ValueError("PNG write failed")
        policy = "grayscale_repeated_losslessly"
    elif pixels.ndim == 3 and pixels.shape[2] == 3:
        path.write_bytes(image)
        policy = "original_png_bytes"
    else:
        raise ValueError("Unexpected CMHT camera channels")
    return pixels, policy


def local_floor(points):
    # Descriptive, uncalibrated road proxy in a fixed forward corridor.
    subset = points[(points[:,0] >= 3) & (points[:,0] < 18) & (np.abs(points[:,1]) < 3), :3]
    lows = []
    for x in range(3, 18):
        for y in range(-3, 3):
            bin_ = subset[(subset[:,0] >= x) & (subset[:,0] < x+1) &
                          (subset[:,1] >= y) & (subset[:,1] < y+1)]
            if len(bin_) >= 8:
                lows.append(np.percentile(bin_, 10, axis=0))
    if len(lows) < 6:
        return None
    low = np.asarray(lows)
    design = np.column_stack((low[:,:2], np.ones(len(low))))
    coeff = np.linalg.lstsq(design, low[:,2], rcond=None)[0]
    keep = np.abs(design @ coeff - low[:,2]) < .3
    if keep.sum() >= 6:
        coeff = np.linalg.lstsq(design[keep], low[keep,2], rcond=None)[0]
    return dict(bins=len(low), z_at_10m=float(coeff[0]*10+coeff[2]),
                longitudinal_slope_degrees=float(np.degrees(np.arctan(coeff[0]))),
                fit_residual_median_m=float(np.median(np.abs(design @ coeff - low[:,2]))))


def timestamp_read(raw, manifest):
    result, valid = {}, {}
    for name, subdir in SENSOR_DIRS.items():
        if name == "label":
            continue
        path = raw / subdir / "timestamp.txt"
        if not path.is_file():
            result[name] = {"available": False}
            continue
        ticks = np.fromstring(path.read_text(), dtype=np.int64, sep=" ")
        delta = np.diff(ticks)
        size = manifest["stream_files"][name]
        contiguous = len(ticks) == size
        monotone = np.all(delta > 0)
        result[name] = dict(available=True, count=len(ticks), strictly_monotone=bool(monotone),
                            step_min_median_max=summarize(delta),
                            gaps_over_twice_median=int((delta > 2*np.median(delta)).sum()),
                            first_tick=int(ticks[0]), last_tick=int(ticks[-1]))
        if contiguous and monotone and manifest["timestamps"][name]["zero_based_contiguous"]:
            valid[name] = ticks
    for name, ticks in valid.items():
        if "lidar" in valid and len(ticks) == len(valid["lidar"]):
            result[name]["minus_lidar_min_median_max"] = summarize(ticks - valid["lidar"])
    return result, valid


def frame_file(raw, kind, frame):
    folder = raw / SENSOR_DIRS[kind]
    matches = [path for path in folder.iterdir() if path.stem.isdecimal() and int(path.stem) == frame]
    if len(matches) != 1:
        raise ValueError("Missing or ambiguous {} in frame {}".format(kind, frame))
    return matches[0]


def convert_drive(drive, root, products, audit, geometry):
    raw = root / drive / "raw"
    out = products / "converted/processed_data" / drive
    out.mkdir(parents=True)
    for folder in ("LIDAR_LIVOX_Tilted", "RADAR_Tilted", "rectified_crop_RGB_L", "rectified_THERMAL_L"):
        (out / folder).mkdir()
    sheet_dir = products / "overlays" / drive
    sheet_dir.mkdir(parents=True)
    source_script = root / "CMHT_projection.py"
    node = next(item for item in ast.parse(source_script.read_text()).body
                if isinstance(item, ast.FunctionDef) and item.name == "bboxLidarToCamera")
    reference = {"np": np, "R": Rotation}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(source_script), "exec"), reference)
    cameras = {name: json.loads((raw / "calib/camera" / (name + ".json")).read_text()) for name in ("front", "ir")}
    cal = {"Livox": {}}
    for name, key, audit_key in (("front", "RGB_L", "rgb"), ("ir", "Thermal_L", "ir")):
        original = raw / "calib/camera" / (name + ".json")
        assert hashlib.sha256(original.read_bytes()).hexdigest() == audit["calibration"][audit_key]["sha256"]
        matrix = np.array(cameras[name]["extrinsic"]).reshape(4, 4)
        np.testing.assert_allclose(matrix[:3,:3].T @ matrix[:3,:3], np.eye(3), atol=1e-10)
        np.testing.assert_allclose(np.linalg.inv(matrix) @ matrix, np.eye(4), atol=1e-10)
        assert np.linalg.det(matrix[:3,:3]) > 0
        cal["Livox"][key] = matrix
        cal[key] = dict(intrinsic=np.array(cameras[name]["intrinsic"]).reshape(3,3))
    if drive == "dusk_clear_0":
        settings = json.loads((raw / "calib/radar/front_points.json").read_text())
        assert all(np.count_nonzero(settings[k]) == 0 for k in ("translation", "coordinatesOffset", "rotation"))
        # The publisher aligned extracted radar at recording time. Reuse the
        # same LiDAR->thermal map so DSERT's inverse composition is identity.
        cal["Radar"] = {"Thermal_L": cal["Livox"]["Thermal_L"].copy()}
    timestamps, ticks = timestamp_read(raw, audit)
    infos, details, orientation, shifts, all_corners = [], [], [], [], []
    author_error = {"front": 0., "ir": 0.}
    for frame, prior in zip(SAMPLES[drive], audit["samples"]):
        assert frame == prior["id"]
        name = "{:04d}".format(frame)
        objects = json.loads(frame_file(raw, "label", frame).read_text())
        boxes, full, yaw = box_arrays(objects)
        assert len(boxes) == prior["labels"]
        for obj, xyz, flat, author in zip(objects, full, yaw, cuboids(objects)):
            np.testing.assert_allclose(xyz, author, atol=1e-10, rtol=0)
            orientation.append(vector(obj["psr"]["rotation"]).tolist())
            shifts.append(float(np.linalg.norm(xyz-flat, axis=1).max()))
        all_corners.extend(full)
        if len(boxes):
            angles = np.array([vector(obj["psr"]["rotation"]) for obj in objects])
            author_input = np.column_stack((boxes[:, :6], np.rad2deg(angles)))
            for key, camera in cameras.items():
                k = np.asarray(camera["intrinsic"]).reshape(3,3)
                t = np.asarray(camera["extrinsic"]).reshape(4,4)
                reference["intrinsic_matrix"] = k.T
                author_uv, author_boxes = reference["bboxLidarToCamera"](
                    author_input, k.T, {"rotation":t[:3,:3].T, "translation":t[:3,3]})
                np.testing.assert_allclose(full, author_boxes, atol=1e-10, rtol=0)
                uv, depth = project(np.array(full).reshape(-1,3), camera)
                valid = depth > 1.
                if valid.any():
                    error = np.linalg.norm(uv[valid]-author_uv.reshape(-1,2)[valid], axis=1).max()
                    author_error[key] = max(author_error[key], float(error))
                    assert error < 1e-8
        lidar, lidar_info = read_cloud(frame_file(raw, "lidar", frame).read_bytes())
        radar, radar_info = read_cloud(frame_file(raw, "radar", frame).read_bytes())
        for key, count in (("lidar", lidar_info), ("radar", radar_info)):
            assert all(count[f] == prior[key][f] for f in ("count", "finite", "fields"))
        assert lidar_info["fields"][3] == "intensity" and radar_info["fields"][3] in ("vr", "v")
        sensor = dict(livox_path=drive + "/LIDAR_LIVOX_Tilted/" + name + ".npy")
        convert_cloud(lidar, "intensity", out / "LIDAR_LIVOX_Tilted" / (name + ".npy"))
        if drive == "dusk_clear_0":
            sensor["radar_path"] = drive + "/RADAR_Tilted/" + name + ".npy"
            convert_cloud(radar, "doppler", out / "RADAR_Tilted" / (name + ".npy"))
        panels, image_stats = [], {}
        for kind, key, folder, alias in (("rgb","front","rectified_crop_RGB_L","rgb_left_path"),
                                         ("ir","ir","rectified_THERMAL_L","thermal_left_path")):
            raw_image = frame_file(raw, kind, frame).read_bytes()
            decoded, policy = camera_payload(raw_image, out / folder / (name + ".png"))
            sensor[alias] = drive + "/" + folder + "/" + name + ".png"
            panel, metrics = image_panel(raw_image, lidar[:,:3], full, cameras[key], kind)
            assert all(metrics[k] == prior[kind][k] for k in ("width", "height", "lidar_in_view","boxes_drawn"))
            panels.append(panel)
            image_stats[kind] = dict(metrics, dtype=str(decoded.dtype), conversion=policy)
        panels.append(bev_panel(lidar, radar if drive == "dusk_clear_0" else radar[:0], full))
        assert cv2.imwrite(str(sheet_dir / (name+".jpg")), np.hstack(panels))
        mapped = [CLASSES[obj["obj_type"]] for obj in objects]
        support = region_mask(boxes)
        distances = cKDTree(lidar[:,:3]).query(radar[:,:3])[0]
        near = (radar[:,0]>0)&(np.hypot(radar[:,0],radar[:,1])<=70)
        details.append(dict(frame=frame, lidar=lidar_info, radar=radar_info, images=image_stats,
                            boxes=len(boxes), region_vehicle=int(sum(name=="Vehicle" and keep for name,keep in zip(mapped,support))),
                            classes=sorted(obj["obj_type"] for obj in objects), floor=local_floor(lidar),
                            radar_near_lidar_median_m=float(np.median(distances[near])) if near.any() else None,
                            raw_timestamp_ticks={k:int(v[frame]) for k,v in ticks.items()}))
        infos.append(dict(sample_idx=frame, sequence_name=drive,
                          sequence_len=max(json.loads((root / drive / "frame-ids.json").read_text())["labeled"])+1,
                          pose=np.eye(4), sensor=sensor, cmht_original=objects,
                          annos=dict(name=np.array(mapped, dtype=str), gt_boxes_livox=boxes.astype(np.float32))))
    xyz = np.array(all_corners).reshape(-1,3)
    reprojection = {}
    for key in cameras:
        camera = cameras[key]
        uv, depth = project(xyz,camera)
        valid = depth > 1.
        t = np.array(camera["extrinsic"]).reshape(4,4)
        k = np.array(camera["intrinsic"]).reshape(3,3)
        other = cv2.projectPoints(xyz[valid],cv2.Rodrigues(t[:3,:3])[0],t[:3,3],k,None)[0].reshape(-1,2)
        error = float(np.max(np.linalg.norm(uv[valid]-other,axis=1)))
        assert error < 1e-8 and int(valid.sum()) == geometry["camera"][key]["corners_depth_above_1m"]
        reprojection[key] = dict(corners=int(valid.sum()), max_px=error, author_reference_max_px=author_error[key],
                                 optical_axis_pitch_deg=float(np.degrees(np.arcsin(t[2,2]))))
    tilted = sum(max(abs(x),abs(y))>1e-6 for x,y,_ in orientation)
    assert tilted == geometry["nonlevel_boxes"]
    assert abs(max(shifts)-geometry["yaw_corner_max_m"]) < 1e-9
    with (out / "label.pkl").open("xb") as f:
        pickle.dump(dict(info=infos, meta=dict(calibration=cal)), f, protocol=4)
    # These private receipts preserve complete orientation and both corner representations.
    (out / "orientation-audit.json").write_text(json.dumps(dict(rpy_rad=orientation, corner_displacement_m=shifts)))
    return dict(samples=details, timestamps=timestamps, boxes=len(shifts), tilted=tilted,
                roll_min_median_max=summarize(np.array(orientation)[:,0]),
                pitch_min_median_max=summarize(np.array(orientation)[:,1]),
                yaw_corner_max_m=max(shifts), yaw_corner_mean_m=float(np.mean(shifts)), projection=reprojection)


def geometry_fixture():
    center = np.array([10., 2., 0.5])
    size = np.array([5., 2., 1.])
    angles = np.array([.2,-.15,.7])
    t = np.eye(4)
    t[:3,:3] = rotation(angles)
    t[:3,3] = [1.,2.,-1.]
    corners = SIGNS * size @ rotation(angles).T + center
    xyz = np.column_stack((corners, np.ones(8)))
    np.testing.assert_allclose((xyz @ t.T) @ np.linalg.inv(t).T, xyz, atol=1e-10, rtol=0)
    np.testing.assert_allclose(corners.mean(0), center, atol=1e-10)
    np.testing.assert_allclose((corners-center) @ rotation(angles), SIGNS*size, atol=1e-10)
    np.testing.assert_allclose(np.arctan2(rotation([0, 0, angles[2]])[1,0],
                                         rotation([0, 0, angles[2]])[0,0]), angles[2], atol=1e-10)
    k = np.array([[800.,0,640],[0,800.,360],[0,0,1.]])
    points = np.array([[1.,1.,10.],[0.,0.,-2.],[0.,0.,0.]])
    original, depth = project(points, dict(intrinsic=k, extrinsic=np.eye(4)))
    assert (depth > 0).tolist() == [True,False,False]
    scaled,_ = project(points, dict(intrinsic=np.diag([.25,.5,1])@k, extrinsic=np.eye(4)))
    np.testing.assert_allclose(scaled[0],original[0]*[.25,.5],atol=1e-10)
    return {"round_trip_tolerance":1e-10,"depth_mask":(depth>0).tolist(),
            "native_pixel":original[0].tolist(),"resized_pixel":scaled[0].tolist()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("private",type=Path)
    parser.add_argument("evidence",type=Path)
    parser.add_argument("--products", type=Path)
    args = parser.parse_args()
    products = args.products or args.private
    repo = Path(__file__).resolve().parents[1]
    audit = json.loads((repo/"runs/cmht-m1-audit/summary.json").read_text())["drives"]
    geometry = json.loads((repo/"runs/cmht-geometry-check/summary.json").read_text())["drives"]
    cv2.setNumThreads(1)
    with ThreadPoolExecutor(max_workers=2) as pool:
        result = dict(zip(SAMPLES, pool.map(lambda d: convert_drive(d,args.private,products,audit[d],geometry[d]), SAMPLES)))
    val = products / "converted/ImageSets/final/val.txt"
    val.parent.mkdir(parents=True)
    val.write_text("\n".join(SAMPLES)+"\n")
    source = Path.home() / "dsert-build/private-source-smoke-20261206-v1/sample/processed_data/Clear/2025_04_15_08_25_27"
    points = np.load(str(source/"LIDAR_LIVOX_Tilted/0067.npy"), allow_pickle=False)
    source_ground = local_floor(np.column_stack([points[k] for k in ("x","y","z")]))
    import pickle5
    with (source/"label.pkl").open("rb") as f:
        calibration = pickle5.load(f)["meta"]["calibration"]["Livox"]
    source_camera_pitch = {name: float(np.degrees(np.arcsin(calibration[name][2,2])))
                           for name in ("RGB_L","Thermal_L")}
    receipt = dict(drives=result, synthetic=geometry_fixture(), source_ground_proxy=source_ground,
                   source_optical_axis_pitch_deg=source_camera_pitch,
                   author_projection_sha256=hashlib.sha256((args.private/"CMHT_projection.py").read_bytes()).hexdigest())
    (args.evidence/"geometry.json").write_text(json.dumps(receipt,indent=2,allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
