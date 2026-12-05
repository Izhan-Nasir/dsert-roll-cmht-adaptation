"""Summarize proposed block sizes and tilt-tail membership from frozen labels only."""
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path.cwd() / 'scripts'))
from convert_cmht_geometry import CLASSES, box_arrays, region_mask

base = Path.home() / 'dsert-build'
geometry = base / 'private-cmht-geometry-20261206-v1'
private = base / 'private-cmht-label-audit-v1'
out = {}

for path in sorted(geometry.glob('*/frame-ids.json')):
    drive = path.parent.name
    frame_table = json.loads(path.read_text())
    eligible = sorted(frame_table['eligible'])
    manifest = json.loads((path.parent / 'manifest.json').read_text())
    label_names = {frame: Path(next(m[1] for m in members if m[0] == 'label')).name
                   for frame, members in manifest['frames']}
    ticks_path = path.parent / 'raw/lidar/timestamp.txt'
    segments = [[]]
    if ticks_path.exists():
        ticks = [int(x) for x in ticks_path.read_text().split()]
        assert len(ticks) == 4929 and all(a < b for a, b in zip(ticks, ticks[1:]))
        run_ids = np.cumsum(np.r_[0, np.diff(ticks) > 200])
        usable_recording_ids = range(len(ticks))
    else:
        raw_lidar = {frame for frame, members in manifest['frames']
                     if any(m[0] == 'lidar' for m in members)}
        assert set(eligible) <= raw_lidar
        index = json.loads((base / 'private-cmht-index-20261206-v1' / (drive + '.json')).read_text())
        usable_recording_ids = sorted(int(Path(m['name']).stem) for m in index['members']
                                      if '/lidar/' in m['name'] and m['name'].endswith('.pcd'))
        assert len(usable_recording_ids) == len(set(usable_recording_ids))
        run_ids = np.cumsum(np.r_[0, np.diff(usable_recording_ids) != 1])
    run_by_id = dict(zip(usable_recording_ids, map(int, run_ids)))
    prev = run_by_id[eligible[0]]
    tails = Counter()
    for frame in eligible:
        run = run_by_id[frame]
        if run != prev:
            segments.append([])
        prev = run
        segments[-1].append(frame)
        objs = json.loads((private / drive / label_names[frame]).read_text())
        vehicles = [o for o in objs if CLASSES.get(o['obj_type']) == 'Vehicle']
        boxes, full, yaw = box_arrays(vehicles)
        if len(boxes):
            delta = np.linalg.norm(np.asarray(full)-np.asarray(yaw), axis=2).max(axis=1)[region_mask(boxes)]
            for threshold in (.05,.10,.15):
                tails[str(threshold)] += int((delta >= threshold).sum())
    blocks = {}
    for width in (50,100,200):
        lengths = [len(segment[i:i+width]) for segment in segments for i in range(0,len(segment),width)]
        assert sum(lengths) == len(eligible)
        blocks[width] = dict(blocks=len(lengths), partial=sum(n<width for n in lengths),
                             min_frames=min(lengths), median_frames=float(np.median(lengths)))
    out[drive] = dict(eligible_frames=len(eligible), segments=len(segments), blocks=blocks,
                      in_region_tail_boxes=dict(tails))
Path(sys.argv[1]).write_text(json.dumps(out,indent=2,sort_keys=True)+'\n')
