"""Fixed-roster A5 test, with the native AP operator run in a CPU subprocess."""
import argparse
import json
import os
from pathlib import Path
import random
import subprocess
import sys
from time import perf_counter

import gpu_diagnostic as g

HERE = Path(__file__).resolve().parent
DRIVES = ('dusk_clear_0','night_rain_1','night_rain_2')
LIMITS = dict(updates=32,forwards=146,seconds=300)


def select():
    _, roster = g.audit()
    source=g.load(g.ROOT/'private-M3-sealed-v1-W6eREP/inputs/scoring-inputs.json')['modes']['CMHT']
    selected=[]
    for drive in DRIVES:
        groups=[[],[],[]]
        for frame in sorted(roster[drive]):
            row=source['{}/{}'.format(drive,frame)]
            with g.np.load(row['path'],allow_pickle=False) as f:
                gt=f['gt_boxes']
                mask=(f['gt_names']=='Vehicle') & g.region_mask(gt)
                distances=g.np.linalg.norm(gt[mask,:2],axis=1)
                group=0 if not len(distances) else (1 if distances.min()<20 else 2)
                groups[group].append((frame,distances.tolist(),f['gt_lidar_points'][mask].tolist(),gt[mask,3:6].tolist()))
        for stratum, group in enumerate(groups):
            if not group:
                raise RuntimeError('Missing predeclared stratum: '+drive+'/'+str(stratum))
            frame,distances,density,dimensions=group[(len(group)-1)//2]
            shard,receipt=roster[drive][frame]
            selected.append(dict(drive=drive,frame=frame,shard=shard,input_receipt_sha256=receipt,roi_seed=g.SEED,
              stratum=stratum,eligible_gt=len(distances),distances=distances,density=density,dimensions=dimensions))
    return selected


def measure(model,entries,datasets):
    output=[]
    with g.torch.no_grad():
        for e in entries:
            ds,b,flags=g.prepare_batch(datasets,e,g.HELD)
            frozen=g.load(g.ROOT/'private-M3-sealed-v1-W6eREP/inputs/scoring-inputs.json')['modes']['CMHT']
            with g.np.load(frozen['{}/{}'.format(e['drive'],e['frame'])]['path'],allow_pickle=False) as old:
                gt=old['gt_boxes'][(old['gt_names']=='Vehicle')&g.region_mask(old['gt_boxes'])]
            g.smoke.load_data_to_gpu(b)
            proposals={}
            def capture(_,__,out):
                proposals.update((k,out[k].detach().cpu().numpy().copy()) for k in ('rois','roi_scores'))
            hook=model.lidar.dense_head.register_forward_hook(capture)
            try:
                pred,_=g._forward_with_suppression(model,b,flags)
            finally:
                hook.remove()
            record={**proposals,**{k:v.detach().cpu().numpy() for k,v in pred[0].items()}}
            x=g.inspect(gt,record)
            proposal_iou=g.overlap(gt,x['props'])
            rows=[]
            for i, box in enumerate(gt):
                j=x['match'].get(i)
                proposal=proposal_iou[i].argmax() if proposal_iou.shape[1] else None
                def errors(other):
                    delta=other-box
                    return dict(center=float(g.np.linalg.norm(delta[:3])),horizontal=float(g.np.linalg.norm(delta[:2])),
                        vertical=float(delta[2]),dimensions=delta[3:6].tolist(),
                        yaw=float((delta[6]+g.np.pi)%(2*g.np.pi)-g.np.pi))
                rows.append(dict(gt=box.tolist(),proposal_iou=float(proposal_iou[i,proposal]) if proposal is not None else 0,
                    proposal_errors=errors(x['props'][proposal]) if proposal is not None else None,
                    best_final_iou=float(x['ious'][i].max()) if x['ious'].shape[1] else 0,
                    matched_iou=float(x['ious'][i,j]) if j is not None else None,
                    matched_confidence=float(x['scores'][j]) if j is not None else None,
                    detection_errors=errors(x['pred'][j]) if j is not None else None))
            output.append(dict(drive=e['drive'],frame=e['frame'],rows=rows,pred=x['pred'].tolist(),scores=x['scores'].tolist(),
                tp=len(x['match']),fp=len(x['pred'])-len(x['match']),fn=len(gt)-len(x['match'])))
    return output


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--roster',type=Path,required=True)
    p.add_argument('--output',type=Path)
    p.add_argument('--approval',type=Path)
    p.add_argument('--select',action='store_true')
    p.add_argument('--restore',action='store_true')
    args=p.parse_args()
    if args.select:
        g.emit(args.roster,select())
        return
    entries=g.load(args.roster)
    approval=g.load(args.approval)
    assert approval['scope']=='a5_fixed_nine' and approval['limits']==LIMITS
    assert approval['roster_sha256']==g.digest(args.roster)
    assert len(entries)==9 and all(sum(e['drive']==d for e in entries)==3 for d in DRIVES)
    g.memory_preflight()
    g.torch.manual_seed(g.SEED); g.np.random.seed(g.SEED); random.seed(g.SEED)
    g.torch.backends.cuda.matmul.allow_tf32=False
    g.torch.backends.cudnn.allow_tf32=False
    out=args.output.resolve()
    assert g.ROOT in out.parents
    output=out/'fresh-restore' if args.restore else out
    output.mkdir(mode=0o700)
    started=perf_counter()
    ds={}
    model=g.initialize(output,entries[0],ds)
    optimizer=g.torch.optim.AdamW(g.selected_parameters(model,g.DENSE+g.ROI).values(),lr=g.LR,weight_decay=0)
    frozen=g.frozen_digest(model)
    identity=dict(roster=entries,limits=LIMITS,checkpoint=g.smoke.CKPT,scope=approval['scope'])
    if args.restore:
        for step in (16,32):
            assert g.restore(out/('update-%04d.pt'%step),model,optimizer,identity)==step
            assert g.frozen_digest(model)==frozen
            assert all(int(v['step']) in (16,32) for v in optimizer.state.values())
        g.emit(output/'complete.json',dict(status='PASS',seconds=perf_counter()-started))
        return
    g.emit(out/'baseline.json',measure(model,entries,ds))
    for phase in (1,2):
        active=g.configure_phase(model,phase)
        assert sum(p.numel() for p in active.values())==[485963,750163][phase-1]
        phase_frozen=g.feasibility.frozen(model)
        for step in range((phase-1)*16+1,phase*16+1):
            start=perf_counter()
            exposures=[entries[(4*(step-1)+i)%9] for i in range(4)]
            data=g.diagnostic_update(model,optimizer,exposures,ds,phase)
            assert g.feasibility.frozen(model)==phase_frozen
            data.update(wall_seconds=perf_counter()-start,peak_allocated=g.torch.cuda.max_memory_allocated(),
                        peak_reserved=g.torch.cuda.max_memory_reserved())
            g.emit(out/('update-%04d.json'%step),data)
        g.save(out/('update-%04d.pt'%step),model,optimizer,identity,phase,step)
    g.emit(out/'final.json',measure(model,entries,ds))


if __name__=='__main__':
    main()
