"""Identify supervision risks without altering or completing annotations."""
from collections import Counter
import json
from pathlib import Path
import pickle
import sys

import numpy as np
from cpu_audit import HELD, INPUT, audit, digest
from convert_cmht_geometry import region_mask, vector
from al3d_utils import box_utils
from overlays.a5_supervision import select
import torch

LIMITS = np.asarray([0,-76.8,-2,76.8,76.8,4])
CELL = 1.6
SHAPE = np.asarray([48,96])
NATIVE_CLASSES = ('Vehicle','Pedestrian','Bike')


def analyze(held):
    folds, roster = audit()
    active = next(x['train'] for x in folds if x['holdout']==held)
    report={}
    for drive in active:
        counts=Counter()
        excluded=Counter()
        seen=set()
        for shard in sorted({number for number,_ in roster[drive].values()}):
            root=INPUT/('shard-%02d'%shard)
            relative='processed_data/{}/label.pkl'.format(drive)
            path=root/relative
            receipt=json.loads((root/'complete.json').read_text())
            assert digest(path)==receipt['files'][relative]['sha256']
            with path.open('rb') as f:
                data=pickle.load(f)['info']
            for row in data:
                sample=row['sample_idx']
                assert row['sequence_name']==drive and sample in roster[drive] and sample not in seen
                seen.add(sample)
                ann=row['annos']
                boxes,names=ann['gt_boxes_livox'],ann['name']
                keep=np.isin(names,NATIVE_CLASSES) & (np.linalg.norm(boxes[:,:2],axis=1)<80.5)
                boxes,names=boxes[keep],names[keep]
                keep=box_utils.mask_boxes_outside_range_numpy(boxes,LIMITS)
                boxes,names=boxes[keep],names[keep]
                tensor=torch.from_numpy(np.column_stack((boxes, np.array([NATIVE_CLASSES.index(n)+1 for n in names]))).astype(np.float32))
                chosen,_=select(tensor,(96,48),(.2,.2),LIMITS,8)
                counts["corrected_positive"]+=len(chosen)
                coords=(boxes[:,:2]-LIMITS[:2])/CELL
                clamped=((coords<0)|(coords>SHAPE-.5)).any(axis=1)
                outside=((coords<0)|(coords>=SHAPE)).any(axis=1)
                cells=np.clip(coords,0,SHAPE-.5).astype(int)
                counts.update(frames=1,empty_native_gt=int(not len(boxes)),native_gt=len(boxes),
                              clamped_centers=int(clamped.sum()), outside_map_centers=int(outside.sum()),
                              outside_map_vehicle_centers=int((outside & (names=='Vehicle')).sum()),
                              conflicting_regression_cells=len(cells)-len(set(map(tuple,cells))),
                              bike_positive=int((names=='Bike').sum()),pedestrian_positive=int((names=='Pedestrian').sum()))
                raw=row['cmht_original']
                for obj in raw:
                    name=obj['obj_type']
                    if name not in ('Car','Truck','Van','Bus','LongVehicle','Pedestrian'):
                        if region_mask(vector(obj['psr']['position'])[None,:])[0]:
                            excluded[name]+=1
        assert seen==set(roster[drive])
        report[drive]=dict(native_supervision=dict(counts),unmapped_raw_objects_in_scoring_region=dict(excluded))
    return dict(held_out=held,training_only=report)


if __name__=='__main__':
    Path(sys.argv[1]).write_text(json.dumps(analyze(HELD),sort_keys=True,indent=2)+'\n')
