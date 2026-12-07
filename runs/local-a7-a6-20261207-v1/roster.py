"""Choose common-support, sequence-diverse A6 measurement frames."""
import json
from pathlib import Path
import sys
import numpy as np
ROOT=Path.home()/'dsert-build'
DRIVES=('dusk_clear_0','night_rain_1','night_rain_2')
raw=json.loads((ROOT/'private-M3-sealed-v1-W6eREP/inputs/scoring-inputs.json').read_text())['modes']

def eligible(items,max_range=20):
    pool=[]
    for key,record in items:
        with np.load(record['path'],allow_pickle=False) as f:
            g=f['gt_boxes']
            volume=np.prod(g[:,3:6],axis=1)
            r=np.linalg.norm(g[:,:2],axis=1)
            angle=np.abs(np.arctan2(g[:,1],g[:,0]))
            mask=(f['gt_names']=='Vehicle')&(g[:,0]>0)&(angle<=np.deg2rad(35))&(r<max_range)&(volume>=10)&(volume<20)
            for i in np.flatnonzero(mask):
                pool.append(dict(frame=key,gt_index=int(i),distance=float(r[i]),dimensions=g[i,3:6].tolist(),
                    object_points=int(f['gt_lidar_points'][i]),sealed_prediction_sha256=record['sha256']))
    return pool

def vector(row):
    return np.log([max(row['distance'],1),*row['dimensions']])

targets=[]
for drive in DRIVES:
    pool=eligible((k,v) for k,v in raw['CMHT'].items() if k.startswith(drive+'/'))
    unique={}
    for row in sorted(pool,key=lambda r:(r['distance'],r['frame'],r['gt_index'])):
        unique.setdefault(row['frame'],row)
    ordered=list(unique.values())
    for i in range(4):
        anchor=ordered[(2*i+1)*len(ordered)//8].copy()
        anchor['mode']='CMHT'
        anchor['radar_retained']=drive=='dusk_clear_0'
        targets.append(anchor)
source=eligible(raw['S5'].items())
expanded=eligible(raw["S5"].items(),40)
picked=[]
groups=set()
for i in (0,2,4,6,8,10):
    available=[r for r in source if r['frame'].rsplit('/',1)[0] not in groups]
    if not available:
        available=[r for r in expanded if r['frame'].rsplit('/',1)[0] not in groups]
    ref=targets[i]
    row=min(available,key=lambda x:(np.linalg.norm(vector(x)-vector(ref)),x['frame'],x['gt_index'])).copy()
    groups.add(row['frame'].rsplit('/',1)[0])
    row['matched_target_anchor']=ref['frame']
    for mode in ('SE','SER'):
        picked.append(dict(row,mode=mode,radar_retained=mode=='SE',
                       sealed_prediction_sha256=raw[mode][row['frame']]['sha256']))
dest=Path(sys.argv[1])
dest.write_text(json.dumps(dict(forwards=24,source=picked,target=targets),indent=2)+'\n')
