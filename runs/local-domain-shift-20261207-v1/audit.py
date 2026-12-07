"""CPU-only frozen detector domain-shift diagnostics."""
import json
import os
from pathlib import Path
import sys
from collections import defaultdict
import numpy as np
from scipy.optimize import linear_sum_assignment

HERE=Path(__file__).resolve().parent
for name in ('local-m3-20261206-v1','local-m5-final-20261206-v1'):
    sys.path.insert(0,str(HERE.parent/name))
import score
from qualitative import overlap, inspect, region_mask

ROOT=Path.home()/'dsert-build'
DRIVES=('dusk_clear_0','night_rain_1','night_rain_2')
MODES=('S5','SE','SER')+DRIVES
GEOM=('length','width','height','volume','length_width','height_width','z','bottom','range','azimuth','yaw','roll','pitch')
ERROR=('iou','xyz','xy','z','length','width','height','rel_length','rel_width','rel_height','yaw')


def stats(a,names):
    a=np.asarray(a).reshape(-1,len(names))
    return {k:dict(n=len(x),mean=float(x.mean()),sd=float(x.std()),
                   quantiles=np.percentile(x,[0,5,25,50,75,95,99,100]).tolist())
            for k,x in zip(names,a.T) if len(x)}


def data_rows(b,tilt):
    l,w,h=b[:,3:6].T
    radial=np.linalg.norm(b[:,:2],axis=1)
    return np.column_stack((l,w,h,l*w*h,l/w,h/w,b[:,2],b[:,2]-h/2,
                            radial,np.arctan2(b[:,1],b[:,0]),b[:,6],tilt))


def error(g,p,iou):
    d=p-g
    return [iou,np.linalg.norm(d[:3]),np.linalg.norm(d[:2]),d[2],*d[3:6],
            *(d[3:6]/g[3:6]),(d[6]+np.pi)%(2*np.pi)-np.pi]


def best(g,p,matrix):
    return [error(b,p[row.argmax()],row.max()) if len(row) and row.max()>0 else None
            for b,row in zip(g,matrix)]


def main():
    m3=ROOT/'private-M3-sealed-v1-W6eREP'
    roster=json.loads((m3/'inputs/scoring-inputs.json').read_text())['modes']
    archive=defaultdict(dict)
    summaries={}
    for mode in MODES:
        raw=roster[mode] if mode in roster else {k:v for k,v in roster['CMHT'].items() if k.startswith(mode+'/')}
        gt_stats=defaultdict(list)
        by_error=defaultdict(list)
        for key,row in raw.items():
            with np.load(row['path'],allow_pickle=False) as x:
                g=x['gt_boxes']
                vehicle=x['gt_names']=='Vehicle'
                b=g[vehicle]
                tilt=x['gt_roll_pitch_yaw'][vehicle,:2] if 'gt_roll_pitch_yaw' in x else np.full((len(b),2),np.nan)
                if mode in ('S5','SE','SER'):
                    tilt=np.full((len(b),2),np.nan)
                matrix=data_rows(b,tilt)
                use=region_mask(b)
                gt_stats['all_cached_vehicle'].extend(matrix)
                gt_stats['eligible'].extend(matrix[use])
                g=b[use]
                points=x['gt_lidar_points'][vehicle][use]
                x1=inspect(g,x)
            pk,pd,scores=x1['props'],x1['pred'],x1['scores']
            pi=overlap(g,pk)
            di=x1['ious']
            pe,fe=best(g,pk,pi),best(g,pd,di)
            for i,gbox in enumerate(g):
                r=np.linalg.norm(gbox[:2])
                tags=('all','distance_'+str(int(r//20)),'volume_'+str(int(np.prod(gbox[3:6])>=20)),
                      'density_'+str(0 if points[i]==0 else 1 if points[i]<5 else 2))
                for tag in tags:
                    by_error[tag].append((pe[i],fe[i],int(points[i])))
                gt_stats[tags[1]].append(matrix[use][i])
                gt_stats[tags[2]].append(matrix[use][i])
            archive[mode][key]=(g,pd,scores,di)
        errors={}
        for tag,items in by_error.items():
            def stage(index):
                rows=[a[index] for a in items if a[index] is not None]
                hits=np.array([x[0] if x is not None else 0 for x in (a[index] for a in items)])
                return dict(valid=len(rows),zero_iou=len(items)-len(rows),stats=stats(rows,ERROR),
                    recall=[float((hits>=i/10).mean()) for i in range(1,10)])
            errors[tag]=dict(gt=len(items),proposal=stage(0),final=stage(1),
                             points=stats([[a[2]] for a in items],('points',)))
        # Unknown orientations remain absent rather than being coded as zero.
        geometry={}
        for tag,items in gt_stats.items():
            a=np.asarray(items).reshape(-1,len(GEOM))
            geometry[tag]={k:stats(a[np.isfinite(a[:,i]),i:i+1],(k,)).get(k)
                           for i,k in enumerate(GEOM)}
        summaries[mode]=dict(geometry=geometry,errors=errors,frames=len(raw))
        print(mode,len(raw),flush=True)
    original=score.CONFIG
    for mode,rows in archive.items():
        def evaluate(kind=None,cutoff=.10):
            frames=[]
            for key,(g,p,s,di) in rows.items():
                pred=p.copy()
                if kind is not None:
                    a,b=linear_sum_assignment(-np.where(di>=cutoff,di,0))
                    keep=di[a,b]>=cutoff
                    indices={'dimensions':[3,4,5],'vertical':[2],'horizontal':[0,1],'yaw':[6],'combined':list(range(7))}[kind]
                    pred[np.ix_(b[keep],indices)]=g[np.ix_(a[keep],indices)]
                frames.append((key,0,g,pred,s))
            return score.ap(frames)
        ap={}
        for cutoff in (.30,.50,.70):
            config=score.metrics_pb2.Config.FromString(original)
            config.iou_thresholds[score.VEHICLE]=cutoff
            score.CONFIG=config.SerializeToString()
            ap[str(cutoff)]=evaluate()
        score.CONFIG=original
        summaries[mode].update(ap_exploratory=ap,
            oracle={str(c):{k:evaluate(k,c) for k in ('dimensions','vertical','horizontal','yaw','combined')} for c in (.10,.30)})
    Path(sys.argv[1]).write_text(json.dumps(summaries,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
