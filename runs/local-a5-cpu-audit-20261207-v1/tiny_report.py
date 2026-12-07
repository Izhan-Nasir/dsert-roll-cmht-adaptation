from pathlib import Path
import json
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'local-m3-20261206-v1'))
import score


def evaluate(rows):
    frames=[(r['drive'],r['frame'],np.asarray([x['gt'] for x in r['rows']]).reshape(-1,7),
             np.asarray(r['pred']).reshape(-1,7),np.asarray(r['scores'])) for r in rows]
    gt=[x for r in rows for x in r['rows']]
    proposals=np.asarray([x['proposal_iou'] for x in gt])
    final=np.asarray([x['best_final_iou'] for x in gt])
    return dict(ap=score.ap(frames),gt=len(gt),tp=sum(r['tp'] for r in rows),fp=sum(r['fp'] for r in rows),
                fn=sum(r['fn'] for r in rows),proposal_mean=float(proposals.mean()),
                proposal_median=float(np.median(proposals)),final_mean=float(final.mean()),
                recall_counts={str(k):int((proposals>=k).sum()) for k in (.25,.5,.7)})


def main(root,out):
    evidence={}
    drives=('dusk_clear_0','night_rain_1','night_rain_2')
    for stage in ('baseline','final'):
        raw=json.loads((root/(stage+'.json')).read_text())
        groups={d:evaluate([r for r in raw if r['drive']==d]) for d in drives}
        pooled=evaluate(raw)
        mean={k:float(np.mean([v[k] for v in groups.values()])) for k in ('ap','proposal_mean','proposal_median','final_mean')}
        mean['recall']={k:float(np.mean([v['recall_counts'][k]/v['gt'] for v in groups.values()])) for k in ('0.25','0.5','0.7')}
        evidence[stage]=dict(drives=groups,pooled=pooled,equal_drive_mean=mean,
           frames=[{k:v for k,v in r.items() if k not in ('pred','scores')} for r in raw])
    for stage, offset in (('phase1',1),('phase2',17)):
        updates=[json.loads((root/('update-%04d.json'%i)).read_text()) for i in range(offset,offset+16)]
        exposures=[e for u in updates for e in u['exposures']]
        def average(items,key):
            return float(np.mean([x[key] for x in items]))
        telemetry=[e['roi_samples'] for e in exposures if e['roi_samples']]
        cls=[t for x in telemetry for t in x['cls_targets']]
        ious=[t for x in telemetry for t in x['sampled_iou']]
        evidence[stage]=dict(update_seconds=average(updates,'wall_seconds'),optimizer_seconds=average(updates,'optimizer_seconds'),
            forward_seconds=average(exposures,'forward_seconds'),backward_seconds=average(exposures,'backward_seconds'),
            peak_allocated=max(u['peak_allocated'] for u in updates),peak_reserved=max(u['peak_reserved'] for u in updates),
            roi_exposures=len(telemetry),roi_counts=dict(zero=cls.count(0),positive=sum(x>0 for x in cls),ignored=sum(x<0 for x in cls),
            regression_valid=sum(x['regression_valid'] for x in telemetry)),
            sampled_iou_quantiles=np.percentile(ious,[0,25,50,75,100]).tolist() if ious else [],
            empty_proposal=sum(e['losses'].get('roi_skip_empty',0) for e in exposures),
            drive_losses={d:{k:average([e['losses'] for e in exposures if e['drive']==d and k in e['losses']],k)
                  for k in sorted({k for e in exposures if e['drive']==d for k in e['losses']})} for d in drives})
    out.write_text(json.dumps(evidence,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main(Path(sys.argv[1]),Path(sys.argv[2]))
