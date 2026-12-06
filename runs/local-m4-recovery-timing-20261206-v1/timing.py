"""Verify sealed inputs and time two paired replicates. No AP values emitted."""
from collections import defaultdict
import json
from pathlib import Path
import sys
from time import perf_counter
import numpy as np

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[1]
sys.path.insert(0,str(REPO/'runs/local-m4-heldout-20261206-v1'))
from recovery import ADAPTED,M3,ROOT,load,load_adapted,file_hash,put_json
import score
import bootstrap
from cmht_evaluator_fixtures import box

NAMES=('x','y','z','length','width','height','yaw')
pin='e2cccce3046584fa277084aa069f6924bfd2ded1957d7e1273e6712e43a9f1d3'
assert file_hash(ADAPTED/'prediction-seal.json')==pin
for name in ('score.py','bootstrap.py'):
    assert file_hash(REPO/'runs/local-m3-20261206-v1'/name)==file_hash(M3/'code'/name)
gt=np.asarray([box(20)])
fixture=('fixture',1,gt,gt,np.ones(1),gt,np.ones(1))
assert np.isclose(score.ap([fixture]),100.,rtol=0,atol=2e-5)
assert score.ap([('fixture',1,gt,gt[:0],np.empty(0),gt,np.ones(1))])==0.
assert score.ap([('fixture',1,gt[:0],gt,np.ones(1),gt,np.empty(0))]) is None
assert not score.region_mask(np.asarray([box(70.001)]))[0]
assert score.region_mask(np.asarray([box(70.)]))[0]

started=perf_counter()
fixed=load(M3/'inputs/scoring-inputs.json')['modes']
baseline_root=ROOT/'private-m3-paired-v1-OAhJOu/CMHT'
production=ROOT/'private-M4-production-20261206-v1'
sealed=load(ADAPTED/'prediction-seal.json')
finals={}
for p in sorted(production.glob('*/fresh-restore/complete.json')):
    restored=load(p)
    assert restored['status']=='PASS' and len(restored['restorations'])==4
    for row in restored['restorations']:
        checkpoint=p.parent.parent/('update-%04d.pt'%row['update'])
        assert file_hash(checkpoint)==row['sha256']
        if row['update']==256:
            finals[p.parent.parent.name]=row['sha256']
assert len(finals)==8
grouped=defaultdict(list)
counters={}
for shard in sealed['shards']:
    label,name=shard.split('/')
    directory=ADAPTED/shard
    proof=load(directory/'complete.json')
    assert proof['checkpoint_sha256']==finals[label]
    method,drive=label.split('-',1)
    native_dir=baseline_root/name
    frozen=load(native_dir/'frames.json')
    frame_rows=load(directory/'frames.json')
    assert set(frozen)=={'{}/{}'.format(drive,frame) for frame in frame_rows}
    agg=counters.setdefault(label,dict(frames=0,failed_frames=0,
                   elements_by_coordinate=[0]*7,max_failed_abs_by_coordinate=[0.]*7,
                   max_abs_by_coordinate=[0.]*7,errors_abs=[]))
    for frame,receipt in frame_rows.items():
        key='{}/{}'.format(drive,frame)
        native=frozen[key]
        assert receipt['adaptation_checkpoint_sha256']==finals[label]
        assert receipt['native_reference_sha256']==native['sha256']
        assert receipt['input_receipt_sha256']==native['input_shard_receipt_sha256']
        with np.load(str(native_dir/native['artifact']),allow_pickle=False) as old, \
                np.load(str(directory/receipt['artifact']),allow_pickle=False) as new:
            fields=('gt_boxes','gt_names','gt_lidar_points','gt_roll_pitch_yaw','roi_labels')
            for k in fields:
                assert np.array_equal(old[k],new[k]),(k,key)
            a,b=old['rois'],new['rois']
            np.testing.assert_allclose(new['roi_scores'],old['roi_scores'],rtol=1e-5,atol=1e-6)
            assert a.shape==b.shape and a.shape[-1]==7
            d=np.abs(b.astype(float)-a.astype(float)).reshape(-1,7)
            bad=(~np.isclose(b,a,rtol=1e-5,atol=1e-6)).reshape(-1,7)
            agg['frames']+=1
            agg['failed_frames']+=int(bad.any())
            agg['errors_abs'].extend(d[bad].tolist())
            agg['elements_by_coordinate']=(np.asarray(agg['elements_by_coordinate'])+bad.sum(axis=0)).tolist()
            if len(d):
                agg['max_abs_by_coordinate']=np.maximum(agg['max_abs_by_coordinate'],d.max(axis=0)).tolist()
                agg['max_failed_abs_by_coordinate']=np.maximum(agg['max_failed_abs_by_coordinate'],
                                                               np.where(bad,d,0).max(axis=0)).tolist()
            assert receipt['proposal_compatibility']['per_gt_recall_equal']
    grouped[label].extend(map(int,frame_rows))
assert sum(x['failed_frames'] for x in counters.values())==682
for label,ids in grouped.items():
    _,drive=label.split('-',1)
    assert len(ids)==len(set(ids)) and set(ids)=={int(k.rsplit('/',1)[1]) for k in fixed['CMHT'] if k.startswith(drive+'/')}
for c in counters.values():
    values=c.pop('errors_abs')
    c['failed_abs_percentiles_50_95_99_100']=np.percentile(values,[50,95,99,100]).tolist() if values else []
put_json(HERE/'proposal-audit.json',dict(coordinates=NAMES,models=counters,exact_counts_classes_per_gt_recall=True))
data=load_adapted(score)
inventory={w:bootstrap.units({d:data['A3',d] for d in score.DRIVES},w) for w in (50,100,200)}
original=load(M3/'uncertainty/complete.json')['block_counts']
assert all({d:len(v) for d,v in parts.items()}==original[str(w)] for w,parts in inventory.items())
lookup={(m,d):{r[1]:r for r in rows} for (m,d),rows in data.items()}


def native_frames(mode):
    groups=defaultdict(list)
    for key,r in fixed[mode].items():
        name,id_=key.rsplit('/',1)
        path=Path(r['path'])
        assert file_hash(path)==r['sha256']
        with np.load(str(path),allow_pickle=False) as x:
            g=x['gt_boxes']
            p=x['pred_boxes'][:,:7]
            mask=score.region_mask
            g=g[(x['gt_names']=='Vehicle')&mask(g)]
            keep=(x['pred_labels']==1)&mask(p)
            groups[name].append((name,int(id_),g,p[keep],x['pred_scores'][keep]))
    return {k:sorted(v,key=lambda item:item[1]) for k,v in groups.items()}


sources={m:native_frames(m) for m in ('S5','SE','SER')}
target={d:{x[1]:x for x in rows} for d,rows in native_frames('CMHT').items()}
for (m,d),rows in data.items():
    assert sum(len(x[2]) for x in rows)==sum(len(x[2]) for x in target[d].values())
    assert all(np.array_equal(x[2],target[d][x[1]][2]) for x in rows)
with np.load(str(M3/'uncertainty/replicates-1000.npz'),allow_pickle=False) as packed:
    names=packed['names'].tolist()
    samples={w:packed['width_'+str(w)].copy() for w in inventory}
load_seconds=perf_counter()-started
rng=np.random.RandomState(2026)
timings=[]
def timed(kind,tags,rows,expected=None):
    start=perf_counter()
    ap=score.ap(rows)
    elapsed=perf_counter()-start
    if expected is not None:
        assert ap==expected, (kind,tags)
    timings.append(dict(kind=kind,rows=len(rows),seconds=elapsed,**tags))

for trial in range(2):
    selected=rng.choice(sorted(sources['S5']),22,replace=True)
    for m,rows in sources.items():
        timed('source',dict(mode=m),[f for seq in selected for f in rows[seq]],
              samples[100][trial,names.index(m)])
    for w,blocks in inventory.items():
        for d in score.DRIVES:
            chosen=rng.randint(0,len(blocks[d]),size=len(blocks[d]))
            ids=[row[1] for i in chosen for row in blocks[d][i]]
            timed('frozen',dict(width=w,drive=d),[target[d][i] for i in ids],samples[w][trial,names.index(d)])
            for m in ('A3','A4'):
                timed('adapted',dict(width=w,drive=d,mode=m),[lookup[m,d][i] for i in ids])
for w,drives in inventory.items():
    for d,blocks in drives.items():
        omitted={row[1] for row in blocks[0]}
        for m in ('A3','A4'):
            timed('leave_one',dict(width=w,drive=d,mode=m),[x for x in data[m,d] if x[1] not in omitted])
adapted=sum(r['seconds'] for r in timings if r['kind']=='adapted')*500
leave=sum(r['seconds']*len(inventory[r['width']][r['drive']]) for r in timings if r['kind']=='leave_one')
put_json(HERE/'timing.json',dict(timings=timings,verified_prediction_seal=pin,verified_final_checkpoints=8,
       reverified_training_checkpoints=32,verified_predictions=sum(map(len,grouped.values())),
       exact_sealed_frozen_replicate_checks=30,block_counts=original,preparation_seconds=load_seconds,
       projected_bootstrap_seconds=adapted,projected_leave_one_seconds=leave,
       proposed_full_ceiling_seconds=int(np.ceil((1.5*(adapted+leave)+load_seconds+60)/300))*300))
