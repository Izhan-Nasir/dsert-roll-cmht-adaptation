"""Gated native Waymo recovery evaluation using sealed M3 draws."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[1]
ROOT=Path.home()/'dsert-build'
ADAPTED=ROOT/'private-M4-heldout-20261206-v1'
PREDICTION_SEAL_SHA='e2cccce3046584fa277084aa069f6924bfd2ded1957d7e1273e6712e43a9f1d3'
M3=ROOT/'private-M3-sealed-v1-W6eREP'
sys.path[:0]=[str(REPO/'runs/local-m3-20261206-v1'),str(REPO/'runs/local-bulk-acquisition-20261206-v1')]
from bulk_io import load, file_hash, verify_complete, put_json


def contrast(s5, frozen, a3, a4, allow):
    result={'equal_drive_mean_frozen_ap':float(np.mean(frozen))}
    for name, values in [('A3',a3),('A4',a4)]:
        recovered=np.asarray(values)-frozen
        gaps=s5-np.asarray(values)
        ratio=np.divide(100*recovered,s5-frozen,out=np.full(4,np.nan),where=allow & ((s5-frozen)!=0))
        result[name+'/ap']=values
        result[name+'/recovery']=recovered
        result[name+'/gap']=gaps
        result[name+'/percent_recovered']=ratio
        result[name+'/equal_drive_mean_ap']=float(np.mean(values))
        result[name+'/equal_drive_mean_gap']=float(np.mean(gaps))
        result[name+'/equal_drive_mean_recovery']=float(np.mean(recovered))
    result['A3_minus_A4']=np.asarray(a3)-a4
    result['equal_drive_mean_A3_minus_A4']=float(np.mean(result['A3_minus_A4']))
    return result


def load_adapted(score):
    seal=ADAPTED/'prediction-seal.json'
    if file_hash(seal)!=PREDICTION_SEAL_SHA:
        raise RuntimeError('Adapted prediction seal SHA-256 mismatch')
    index=load(seal)
    assert index['predictions']==17992 and index['complete_models']==8
    modes={}
    plan=load(REPO/'runs/local-source-annotation-contract-20261206-v1/bulk-budget.json')['shards']
    m3_inputs=load(M3/'inputs/scoring-inputs.json')['modes']
    masks=score.region_mask
    for method in ('A3','A4'):
        for drive in score.DRIVES:
            frames=[]
            for spec in plan:
                if spec.get('drive')!=drive:
                    continue
                folder=ADAPTED/(method+'-'+drive)/('shard-%02d'%spec['shard'])
                assert file_hash(folder/'complete.json')==index['shards'][str(folder.relative_to(ADAPTED))]
                proof=verify_complete(folder,spec['plan_sha256'])
                journal=load(folder/'frames.json')
                assert set(map(int,journal))==set(proof['original_ids'])
                for id_,row in journal.items():
                    with np.load(str(folder/row['artifact']),allow_pickle=False) as a:
                        g=a['gt_boxes']
                        pd=a['pred_boxes'][:,:7]
                        gm=(a['gt_names']=='Vehicle')&masks(g)
                        pm=(a['pred_labels']==1)&masks(pd)
                        box=a['rois'][0,:,:7]
                        valid=np.flatnonzero((box[:,3:6]>0).all(axis=1))
                        top=valid[np.argsort(-a['roi_scores'][0][valid],kind='mergesort')[:100]]
                        frames.append((drive,int(id_),g[gm],pd[pm],a['pred_scores'][pm],box[top],a['gt_lidar_points'][gm]))
            frames.sort(key=lambda x:x[1])
            assert {'{}/{}'.format(drive,f[1]) for f in frames}=={k for k in m3_inputs['CMHT'] if k.startswith(drive+'/')}
            modes[method,drive]=frames
    return modes


def plain(value):
    if isinstance(value,dict):
        return {k:plain(v) for k,v in value.items()}
    if isinstance(value,(list,tuple,np.ndarray)):
        return [plain(x) for x in value]
    if isinstance(value,(np.floating,float)):
        return float(value) if np.isfinite(value) else None
    return value


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--approval',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--timing-only',action='store_true')
    args=p.parse_args()
    expected='adapted_timing_only' if args.timing_only else 'adapted_scoring_and_uncertainty'
    approval=load(args.approval)
    if approval.get('scope')!=expected:
        p.error('Approval scope does not match the requested execution')
    if not args.timing_only:
        adjudication=approval.get('scientific_adjudication',{})
        if (adjudication.get('status')!='approved' or
                adjudication.get('prediction_seal_sha256')!=PREDICTION_SEAL_SHA or
                not adjudication.get('authority') or not adjudication.get('confirmation_reference')):
            p.error('Full recovery requires documented scientific adjudication for this seal')
    output=args.output.resolve()
    assert ROOT in output.parents
    output.mkdir(mode=0o700)
    for name in ('score.py','bootstrap.py'):
        assert file_hash(REPO/'runs/local-m3-20261206-v1'/name)==file_hash(M3/'code'/name)
    import score
    import bootstrap

    began=perf_counter()
    modes=load_adapted(score)
    base=load(M3/'baseline/point-estimates.json')['readings']
    source_n=len({k.rsplit('/',1)[0] for k in load(M3/'inputs/scoring-inputs.json')['modes']['S5']})
    assert source_n==22
    original=np.asarray([base[d]['ap_points'] for d in score.DRIVES])
    inventory={w:bootstrap.units({d:modes['A3',d] for d in score.DRIVES},w) for w in (50,100,200)}
    expected_blocks=load(M3/'uncertainty/complete.json')['block_counts']
    assert all({d:len(v) for d,v in inv.items()}==expected_blocks[str(w)] for w,inv in inventory.items())
    lookup={(m,d):{frame[1]:frame for frame in values} for (m,d),values in modes.items()}
    with np.load(str(M3/'uncertainty/replicates-1000.npz'),allow_pickle=False) as packed:
        names=packed['names'].tolist()
        samples={w:packed['width_'+str(w)].copy() for w in (50,100,200)}
    baseline_drop=base['S5']['ap_points']-original
    allow=(baseline_drop>0)&np.array([np.percentile(samples[100][:,names.index(d+'/total_loss')],2.5)>0
                                    for d in score.DRIVES])
    allow_width={w:(baseline_drop>0)&np.array([np.percentile(packed[:,names.index(d+'/total_loss')],2.5)>0
                                              for d in score.DRIVES]) for w,packed in samples.items()}
    rng=np.random.RandomState(2026)
    started=perf_counter()
    if not args.timing_only:
        estimates={m:{d:score.result(modes[m,d]) for d in score.DRIVES} for m in ('A3','A4')}
        contrasts=contrast(base['S5']['ap_points'],original,
                  [estimates['A3'][d]['ap_points'] for d in score.DRIVES],
                  [estimates['A4'][d]['ap_points'] for d in score.DRIVES],allow)
        put_json(output/'points.json',plain(dict(estimates=estimates,contrasts=contrasts)))
    result={w:[] for w in inventory}
    count=2 if args.timing_only else 1000
    def ap_frames(method,drive,ids):
        value=score.ap([lookup[method,drive][i] for i in ids])
        return np.nan if value is None else value
    for n in range(count):
        # Consume the exact original source draw before the ordered target draws.
        rng.choice(source_n,source_n,replace=True)
        for width,blocks in inventory.items():
            ap={'A3':[],'A4':[]}
            frozen=[samples[width][n,names.index(d)] for d in score.DRIVES]
            for drive in score.DRIVES:
                selected=rng.randint(0,len(blocks[drive]),size=len(blocks[drive]))
                keys=[row[1] for idx in selected for row in blocks[drive][idx]]
                for method in ('A3','A4'):
                    ap[method].append(ap_frames(method,drive,keys))
            result[width].append(contrast(samples[width][n,names.index('S5')],np.asarray(frozen),
                                          ap['A3'],ap['A4'],allow_width[width]))
    elapsed=perf_counter()-started
    if args.timing_only:
        put_json(output/'timing.json',dict(calls=48,replicates=2,evaluation_seconds=elapsed,
            elapsed_with_collection=perf_counter()-began,extrapolated_bootstrap_seconds=500*elapsed))
        return

    def ci(values):
        v=np.asarray(values,dtype=float)
        if v.ndim==1:
            ok=v[np.isfinite(v)]
            return dict(valid=int(ok.size),fraction=len(ok)/len(v),
                        interval=np.percentile(ok,[2.5,97.5]).tolist() if len(ok) else None)
        return [ci(v[:,i]) for i in range(v.shape[1])]
    put_json(output/'intervals.json',{w:{key:ci([row[key] for row in rows]) for key in rows[0]}
                                     for w,rows in result.items()})
    put_json(output/'replicate-values.json',plain(result))

    leave=load(M3/'uncertainty/leave-one-unit.json')
    a3=[estimates['A3'][d]['ap_points'] for d in score.DRIVES]
    a4=[estimates['A4'][d]['ap_points'] for d in score.DRIVES]
    source=[dict(removed_sequence=x['removed_sequence'],metrics=contrast(x['metrics']['S5'],original,a3,a4,allow))
            for x in leave['source']]
    target={}
    for width,drives in leave['target'].items():
        target[width]=[]
        for pos,drive in enumerate(score.DRIVES):
            for entry in drives[drive]:
                block=entry['removed_block']
                drop={row[1] for row in inventory[int(width)][drive][block]}
                keys=[row[1] for row in modes['A3',drive] if row[1] not in drop]
                assert len(drop)==entry['removed_frames']
                a=a3[:]
                b=a4[:]
                a[pos]=ap_frames('A3',drive,keys)
                b[pos]=ap_frames('A4',drive,keys)
                frozen=original.copy()
                frozen[pos]=entry['metrics'][drive]
                target[width].append(dict(drive=drive,removed_block=block,
                    metrics=contrast(base['S5']['ap_points'],frozen,a,b,allow_width[int(width)])))
    put_json(output/'leave-one-unit.json',plain(dict(source=source,target=target)))


if __name__=='__main__':
    main()
