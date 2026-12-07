"""Bounded CPU-only width calibration on three development drives."""
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import linear_sum_assignment
HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE.parent/x) for x in ('local-domain-shift-20261207-v1','local-m3-20261206-v1','local-m5-final-20261206-v1')]
from audit import ROOT, DRIVES, overlap, region_mask, score, stats

def correspondence(gt,p):
    iou=overlap(gt,p)
    a,b=linear_sum_assignment(-np.where(iou>=.5,iou,0))
    keep=iou[a,b]>=.5
    return a[keep],b[keep],iou

def predictions(path):
    with np.load(path,allow_pickle=False) as f:
        p=f['pred_boxes'][:,:7]
        use=(f['pred_labels']==1)&region_mask(p)
        return p[use],f['pred_scores'][use]

def ground_truth(path):
    with np.load(path,allow_pickle=False) as f:
        gt=f['gt_boxes']
        return gt[(f['gt_names']=='Vehicle')&region_mask(gt)]

def evaluate(frames):
    gt=np.concatenate([f[2] for f in frames])
    pd=np.concatenate([f[3] for f in frames])
    def ids(col):
        return np.repeat(np.arange(len(frames),dtype=np.int64),[len(r[col]) for r in frames])
    z=score.py_metrics_ops.detection_metrics(
        pd,np.full(len(pd),score.VEHICLE,np.uint8),np.concatenate([f[4] for f in frames]),
        ids(3),np.zeros(len(pd),bool),gt,np.full(len(gt),score.VEHICLE,np.uint8),
        ids(2),np.ones(len(gt),np.uint8),score.CONFIG)
    width,iou,best=[],[],[]
    for _,_,g,p,_ in frames:
        a,b,m=correspondence(g,p)
        width.extend((p[b,4]-g[a,4]).tolist())
        iou.extend(m[a,b].tolist())
        best.extend(m.max(axis=1).tolist() if m.shape[1] else [0]*len(g))
    return dict(ap=float(z[0].numpy()[score.LEVEL])*100,native_pr=z[2].numpy()[score.LEVEL].tolist(),
      matched_gt=len(iou),unmatched_gt=len(gt)-len(iou),detections=len(pd),
      median_width_error=float(np.median(width)),
      matched_iou=stats(iou,('iou',))['iou'],best_iou=stats(best,('iou',))['iou'])

def main():
    root=ROOT/'private-M3-sealed-v1-W6eREP'
    sealed=json.loads((root/'inputs/scoring-inputs.json').read_text())['modes']['CMHT']
    paths={drive:[(int(k.rsplit('/',1)[1]),v['path']) for k,v in sealed.items()
                  if k.startswith(drive+'/')] for drive in DRIVES}
    out={}
    for held in DRIVES:
        fits={}
        for drive in (d for d in DRIVES if d!=held):
            ratios=[]
            for _,path in paths[drive]:
                p,_=predictions(path)
                gt=ground_truth(path)
                a,b,_=correspondence(gt,p)
                ratios.extend(np.log(gt[a,4]/p[b,4]).tolist())
            fits[drive]=dict(matches=len(ratios),median_log_ratio=float(np.median(ratios)))
        multiplier=float(np.exp(np.mean([r['median_log_ratio'] for r in fits.values()])))
        masks=[predictions(path) for _,path in paths[held]]
        corrected=[p.copy() for p,_ in masks]
        for p in corrected:
            p[:,4]*=multiplier
        base=[]
        changed=[]
        for (frame,path),(p,s),c in zip(paths[held],masks,corrected):
            assert p.shape==c.shape and np.array_equal(p[:,[0,1,2,3,5,6]],c[:,[0,1,2,3,5,6]])
            g=ground_truth(path)
            base.append((held,frame,g,p,s))
            changed.append((held,frame,g,c,s))
        b,a=evaluate(base),evaluate(changed)
        out[held]=dict(fitting=fits,multiplier=multiplier,baseline=b,corrected=a,delta=a['ap']-b['ap'])
    delta=[r['delta'] for r in out.values()]
    result=dict(folds=out,mean_delta=float(np.mean(delta)),positive_drives=sum(x>0 for x in delta),
                passed=bool(np.mean(delta)>=2 and sum(x>0 for x in delta)>=2 and min(delta)>=-1))
    Path(sys.argv[1]).write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':
    main()
