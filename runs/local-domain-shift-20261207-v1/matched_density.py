"""Support-stratified comparison using full released box point counts."""
import json
from collections import defaultdict
from pathlib import Path
import sys
import numpy as np
from points import SOURCE,DRIVES


def main(out):
    m=json.loads(SOURCE.read_text())['modes']
    all_rows={}
    for drive in ('S5',)+DRIVES:
        records=m['S5'] if drive=='S5' else {k:v for k,v in m['CMHT'].items() if k.startswith(drive+'/')}
        strata=defaultdict(list)
        for row in records.values():
            with np.load(row['path'],allow_pickle=False) as data:
                boxes=data['gt_boxes']
                r=np.linalg.norm(boxes[:,:2],axis=1)
                a=np.abs(np.arctan2(boxes[:,1],boxes[:,0]))
                mask=(data['gt_names']=='Vehicle')&(r<=70)&(a<=np.deg2rad(35))&(boxes[:,0]>=0)
                for z,k,n in zip(r[mask],np.prod(boxes[mask,3:6],axis=1),data['gt_lidar_points'][mask]):
                    key='range{}_vol{}'.format(np.searchsorted([20,40,60],z,side='right'),
                                                 np.searchsorted([10,20,30],k,side='right'))
                    strata[key].append((int(n),float(n/k)))
        outrows={}
        for key,values in sorted(strata.items()):
            array=np.asarray(values)
            outrows[key]=dict(n=len(array),zero=int((array[:,0]==0).sum()),under_five=int((array[:,0]<5).sum()),
                points_and_density_q25_50_75=np.percentile(array,[25,50,75],axis=0).tolist())
        all_rows[drive]=outrows
    out.write_text(json.dumps(all_rows,indent=2)+'\n')


if __name__=='__main__':
    main(Path(sys.argv[1]))
