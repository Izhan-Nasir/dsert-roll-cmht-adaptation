"""Offline ranking and geometric correspondence for saved A5 Vehicle outputs."""
import json
from pathlib import Path
import sys

from tiny import g
from scipy.optimize import linear_sum_assignment

np=g.np


def paired(a,b,cutoff):
    matrix=g.overlap(a,b)
    left,right=linear_sum_assignment(-np.where(matrix>=cutoff,matrix,0))
    return {int(i):int(j) for i,j in zip(left,right) if matrix[i,j]>=cutoff}


def read(path):
    return json.loads(path.read_text())


def boxes(values):
    return np.asarray(values,dtype=float).reshape(-1,7)


def audit(root):
    stages=[read(root/(s+'.json')) for s in ('baseline','final')]
    out={'frames':[],'ranking':{}}
    ranked=[[],[]]
    bulk=g.ROOT/'private-bulk-acquisition-20261206-v1'
    roster={(e['drive'],e['frame']):e for e in read(Path(__file__).with_name('tiny-roster.json'))}
    for a,b in zip(*stages):
        key=a['drive'],a['frame']
        assert key==(b['drive'],b['frame']) and key[0]!='night_rain_0'
        gt=boxes([x['gt'] for x in a['rows']])
        assert [x['gt'] for x in a['rows']]==[x['gt'] for x in b['rows']]
        preds=[boxes(r['pred']) for r in (a,b)]
        corr=paired(*preds,.3)
        meta=roster[key]
        raw=bulk/('shard-%02d'%meta['shard'])/'raw/label'/('{:08d}.json'.format(key[1]))
        objects=read(raw)
        from convert_cmht_geometry import box_arrays, CLASSES
        unsupported=box_arrays([x for x in objects if x['obj_type'] not in CLASSES])[0]
        state=[]
        for stage,(r,p) in enumerate(zip((a,b),preds)):
            matches=paired(gt,p,.5)
            assert len(matches)==r['tp']
            ious=g.overlap(gt,p)
            excluded=g.overlap(unsupported,p)
            labels=[]
            for j,score in enumerate(r['scores']):
                if j in matches.values():
                    label='tp'
                elif any(ious[i,j]>=.5 for i in matches):
                    label='duplicate'
                elif len(gt) and ious[:,j].max()>=.1:
                    label='localization'
                elif len(unsupported) and excluded[:,j].max()>=.25:
                    label='unsupported_overlap'
                else:
                    label='unmatched_unverified_background'
                labels.append(label)
                ranked[stage].append(dict(drive=key[0],frame=key[1],index=j,score=score,label=label))
            state.append(labels)
        out['frames'].append(dict(drive=key[0],frame=key[1],labels=state,
            retained=[dict(before=i,after=j,before_type=state[0][i],after_type=state[1][j],
              confidence_delta=b['scores'][j]-a['scores'][i],iou=float(g.overlap(preds[0][i:i+1],preds[1][j:j+1])[0,0]))
              for i,j in corr.items()],
            disappeared=[i for i in range(len(preds[0])) if i not in corr],
            appeared=[j for j in range(len(preds[1])) if j not in corr.values()]))
    for name,items in zip(('baseline','final'),ranked):
        stage={}
        for drive in ('all','dusk_clear_0','night_rain_1','night_rain_2'):
            n=sum(r['eligible_gt'] for k,r in roster.items() if drive in ('all',k[0]))
            order=sorted((r for r in items if drive in ('all',r['drive'])),key=lambda r:-r['score'])
            ranks=[i for i,x in enumerate(order,1) if x['label']=='tp']
            def point(entries):
                tp=sum(x['label']=='tp' for x in entries)
                return dict(precision=tp/len(entries) if entries else None,recall=tp/n,count=len(entries))
            stage[drive]=dict(tp_ranks=ranks,unmatched_above_tp=[x-i for i,x in enumerate(ranks,1)],
                tp_scores=[x['score'] for x in order if x['label']=='tp'],
                unmatched_scores=[x['score'] for x in order if x['label']!='tp'],
                curve=[dict(score=t,**point([x for x in order if x['score']>=t])) for t in sorted({x['score'] for x in order},reverse=True)],
                fixed={str(t):point([x for x in order if x['score']>=t]) for t in (.1,.25,.5,.75)})
        out['ranking'][name]=stage
    return out


if __name__=='__main__':
    Path(sys.argv[2]).write_text(json.dumps(audit(Path(sys.argv[1])),indent=2)+'\n')
