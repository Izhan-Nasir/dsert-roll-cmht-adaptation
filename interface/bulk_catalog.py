"""Read-only index of sealed bulk acquisitions."""
import hashlib
import io
import json
import re
import pickle
from functools import lru_cache
from pathlib import Path
import numpy as np

SENSORS = {'lidar': 'LIDAR_LIVOX_Tilted', 'rgb': 'rectified_crop_RGB_L',
           'thermal': 'rectified_THERMAL_L', 'radar': 'RADAR_Tilted', 'event': 'VOXEL_L'}

def catalog(root):
    frames = {}
    for receipt in sorted(root.glob('shard-*/complete.json')):
        if not receipt.resolve().is_relative_to(root):
            continue
        files = json.loads(receipt.read_text())['files']
        for name, evidence in files.items():
            match = re.fullmatch(r'processed_data/([\w/]+)/([\w]+)/([0-9]+)\.(npy|png|jpg|npz)', name)
            if not match:
                continue
            sequence, folder, frame, ext = match.groups()
            sensor = next((k for k,v in SENSORS.items() if folder == v), None)
            if sensor is None:
                continue
            identity = ('source' if '/' in sequence else 'target', sequence, str(int(frame)))
            assets = frames.setdefault(identity, {})
            assets[sensor] = (receipt.parent / name, evidence, ext)
            label = f'processed_data/{sequence}/label.pkl'
            if label in files:
                assets['label'] = (receipt.parent / label, files[label], 'pkl')
    return {key: value for key, value in frames.items() if 'lidar' in value}

def read_sensor(root, record):
    path, evidence, extension = record
    path = path.resolve()
    if not path.is_relative_to(root) or path.stat().st_size != evidence['size']:
        raise ValueError('Invalid sealed artifact')
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != evidence['sha256']:
        raise ValueError('Sealed artifact digest mismatch')
    return data, extension

def lidar_display(data):
    array = np.load(io.BytesIO(data), allow_pickle=False)
    stride = max(1, (len(array) + 19999) // 20000)
    cloud = np.column_stack([array[k][::stride] for k in ('x','y','z','intensity')])
    return cloud[np.isfinite(cloud).all(axis=1)].astype('<f4').tobytes()

@lru_cache(maxsize=6)
def labels(root, path, digest, size):
    raw, _ = read_sensor(root, (path, {'sha256': digest, 'size': size}, 'pkl'))
    document = pickle.loads(raw)
    return document['meta']['calibration'], {str(int(f['sample_idx'])): f for f in document['info']}

def scene(root, identity, assets):
    path, evidence, _ = assets['label']
    calibration, index = labels(root, path, evidence['sha256'], evidence['size'])
    frame = index[identity[2]]
    if frame['sequence_name'] != identity[1]:
        raise ValueError('Sealed label identity mismatch')
    names = frame['annos']['name']
    originals = [obj['obj_type'] for obj in frame['cmht_original']] if identity[0]=='target' else names
    annotations = [{'original': str(original), 'mapped': str(mapped), 'box': box[:7].tolist()}
                   for original, mapped, box in zip(originals, names, frame['annos']['gt_boxes_livox'])]
    cameras = {camera: {'shape': np.asarray(calibration[camera].get('shape')).tolist(),
                        'intrinsic': np.asarray(calibration[camera]['intrinsic']).tolist(),
                        'lidar_to_camera': np.asarray(calibration['Livox'][camera]).tolist()}
               for camera in ('RGB_L','Thermal_L') if camera in calibration}
    return annotations, cameras, calibration

def radar_display(data, calibration):
    array = np.load(io.BytesIO(data), allow_pickle=False)
    transform = np.linalg.solve(calibration['Livox']['Thermal_L'], calibration['Radar']['Thermal_L'])
    positions = np.column_stack([array['x'], array['y'], array['z'], np.ones(len(array))])
    points = np.column_stack([(positions @ transform.T)[:, :3], array['doppler']])
    return points[np.isfinite(points).all(axis=1)].astype('<f4').tobytes()

def event_slice(data, index):
    with np.load(io.BytesIO(data), allow_pickle=False) as archive:
        voxel = archive['voxel']
    if voxel.shape != (5, 704, 1152) or voxel.dtype != np.float32 or not 0 <= index < 5:
        raise ValueError('Unsupported event voxel layout or bin')
    values = voxel[index, ::2, ::2]
    if not np.isfinite(values).all():
        raise ValueError('Non-finite event voxel')
    return values.astype('<f4').tobytes()
def voxel_digest(data):
    with np.load(io.BytesIO(data), allow_pickle=False) as archive:
        return hashlib.sha256(archive['voxel'].tobytes()).hexdigest()
