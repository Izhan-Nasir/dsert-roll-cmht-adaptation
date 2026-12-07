"""Bounded A5 GPU diagnostic. Requires a separate scientific and execution receipt."""
import argparse
import builtins
import io
import cv2
from contextlib import ExitStack
from a5_checks import check
import json
import os
from pathlib import Path
import random
import subprocess
import sys
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
ROOT = Path.home()/'dsert-build'
sys.path[:0] = [str(REPO),str(REPO/'runs/local-m4-preparation-20261206-v1'),
               str(REPO/'runs/local-m5-final-20261206-v1')]
import feasibility
from feasibility import audit, build, digest, load, prepare_batch, smoke
from checkpointing import rng_state
from overlays.dsert import _forward_with_suppression
from overlays.dsert_a5 import DENSE, ROI, configure_phase, native_loss, selected_parameters
from qualitative import overlap, inspect, region_mask

ACCUMULATION = 4
LR = 1e-4
SEED = 2026
HELD = 'night_rain_0'
FRAMES = (('dusk_clear_0',90),('night_rain_1',0),('night_rain_2',0))
LIMITS = {'phase1_updates':4,'phase2_updates':4,'gpu_forwards':41,'timeout_seconds':300}


def approval_gate(path):
    approval=load(path)
    if (approval.get('scope')!='a5_bounded_gradient_and_tiny_set' or
            approval.get('holdout')!=HELD or approval.get('limits')!=LIMITS or
            approval.get('supervision_resolution')!='approved' or
            not approval.get('scientific_confirmation_reference')):
        raise ValueError('A5 unresolved supervision or missing bounded GPU authorization')
    if (approval.get('cpu_audit_sha256')!=digest(HERE/'audit.json') or
            approval.get('supervision_audit_sha256')!=digest(HERE/'corrected-counts.json')):
        raise ValueError('A5 approval refers to different CPU evidence')
    return approval


def phase_for(update):
    if not 1<=update<=1024:
        raise ValueError('A5 update outside the planned protocol')
    return 1 if update<=256 else 2


def memory_preflight():
    gpu = subprocess.check_output(['nvidia-smi','--query-gpu=name,memory.free',
                                  '--format=csv,noheader,nounits']).decode().strip().splitlines()
    if len(gpu)!=1 or 'RTX 3080' not in gpu[0] or int(gpu[0].split(',')[1])<7500:
        raise RuntimeError('The proposed diagnostic requires a single RTX 3080 with 7,500 MiB free')
    available = next(int(x.split()[1]) for x in Path('/proc/meminfo').read_text().splitlines()
                     if x.startswith('MemAvailable:'))
    if available<8*1024**2:
        raise RuntimeError('The proposed diagnostic requires 8 GiB available system RAM')
    return dict(gpu=gpu[0],host_available_kib=available)


def frozen_digest(model):
    candidate=set(selected_parameters(model,DENSE+ROI))
    return feasibility.target.audit.parity.digest({k:v for k,v in model.state_dict().items() if k not in candidate})


def initialize(output,entry,datasets):
    source=Path(os.environ['DETECTOR_SOURCE'])
    if subprocess.check_output(['git','rev-parse','HEAD'],cwd=str(source)).decode().strip()!=smoke.REV:
        raise ValueError('A5 upstream revision differs')
    os.chdir(str(source/'detection/tools'))
    smoke.cfg_from_yaml_file(smoke.CONFIG,smoke.cfg)
    config=(smoke.CONFIG,smoke.cfg.DATA_CONFIG['_BASE_CONFIG_'])
    for name in config:
        if Path(name).read_bytes()!=subprocess.check_output(['git','show','HEAD:detection/tools/'+name],cwd=str(source)):
            raise ValueError('A5 released configuration differs')
    smoke.cfg.ROOT_DIR=source/'detection'
    smoke.cfg.TAG=Path(smoke.CONFIG).stem
    smoke.cfg.EXP_GROUP_PATH='det_model_cfgs/dsert'
    ds,_,flags=prepare_batch(datasets,entry,HELD)
    cuda=ROOT/'private-source-smoke-20261206-v1/checkpoint_epoch_20.pth'
    model=build(smoke.cfg.MODEL,len(smoke.cfg.CLASS_NAMES),ds,flags)
    smoke.coverage(model,cuda,output)
    model.cuda().eval()
    assert not torch.is_autocast_enabled()
    assert all(p.dtype==torch.float32 for p in model.parameters())
    return model


def evaluation(model,entries,datasets):
    results={}
    with torch.no_grad():
        for e in entries:
            _,b,flags=prepare_batch(datasets,e,HELD)
            gt=b['gt_boxes'][0]
            gt=gt[(gt[:,-1]==1) & region_mask(gt),:7].copy()
            smoke.load_data_to_gpu(b)
            proposals={}
            def capture(_,__,out):
                proposals.update((k,out[k].detach().cpu().numpy().copy()) for k in ('rois','roi_scores'))
            hook=model.lidar.dense_head.register_forward_hook(capture)
            try:
                pred,_=_forward_with_suppression(model,b,flags)
            finally:
                hook.remove()
            record={**proposals,**{k:v.detach().cpu().numpy() for k,v in pred[0].items()}}
            x=inspect(gt,record)
            ious=overlap(gt,x['props'])
            best=ious.max(axis=1) if ious.shape[1] else np.zeros(len(gt))
            results[e['drive']]=dict(gt=len(gt),best_proposal_iou=best.tolist(),
                 proposal_hits={str(i):int((best>=i).sum()) for i in (.25,.50,.70)},detections=len(x['pred']),fp=len(x['pred'])-len(x['match']),matches=len(x['match']),
                 matched_iou=[float(x['ious'][i,j]) for i,j in sorted(x['match'].items())],
                 prediction=record)
    return results


def diagnostic_update(model,optimizer,entries,datasets,phase):
    active={n:p for n,p in model.named_parameters() if p.requires_grad}
    optimizer.zero_grad(set_to_none=True)
    record=[]
    changed_before={n:p.detach().clone() for n,p in active.items()}
    for e in entries:
        reads=[]
        with ExitStack() as stack:
            for owner,name in ((builtins,'open'),(io,'open'),(np,'load'),(cv2,'imread')):
                wrapper=feasibility.target.audit.record_open(getattr(owner,name),name,reads,ROOT)
                stack.enter_context(patch.object(owner,name,wrapper))
            _,batch,flags=prepare_batch(datasets,e,HELD)
        if any('rectified_event' in row['path'].lower() or '/voxel_l/' in row['path'].lower()
               for row in reads):
            raise RuntimeError('Unexpected event input file access')
        smoke.load_data_to_gpu(batch)
        torch.cuda.synchronize()
        start=perf_counter()
        roi_samples={}
        def objective(m,b,f):
            loss,metrics,_=native_loss(m,b,f,phase)
            if 'rcnn_loss' in metrics:
                ret=m.lidar.roi_head.forward_ret_dict
                mask=ret['reg_valid_mask'].bool()
                assert (ret['rois'][mask][...,3:6]>0).all()
                roi_samples.update(regression_valid=int(mask.sum()),
                    cls_targets=ret['rcnn_cls_labels'].detach().cpu().flatten().tolist(),
                    sampled_iou=ret['gt_iou_of_rois'].detach().cpu().flatten().tolist())
            return {'loss':loss},metrics,{}
        (value,losses,_),suppression=check(model,batch,flags,phase,objective)
        suppression['event_file_reads']=0
        torch.cuda.synchronize()
        forward=perf_counter()-start
        loss=value['loss']
        if loss.dtype!=torch.float32 or not torch.isfinite(loss).item() or not all(np.isfinite(v) for v in losses.values()):
            raise RuntimeError('Nonfinite or non-FP32 A5 loss')
        start=perf_counter()
        (loss/ACCUMULATION).backward()
        torch.cuda.synchronize()
        record.append(dict(frame=e['frame'],drive=e['drive'],losses=losses,suppression=suppression,
                           forward_seconds=forward,backward_seconds=perf_counter()-start,roi_samples=roi_samples))
    has_roi = any('rcnn_loss' in x['losses'] for x in record)
    gradients={}
    for name, p in model.named_parameters():
        if name in active:
            if p.grad is None and 'lidar.roi_head.' in name and not has_roi:
                continue
            if p.grad is None or not torch.isfinite(p.grad).all().item():
                raise RuntimeError('Missing or invalid gradient: '+name)
            gradients[name]=float(p.grad.norm())
        elif p.grad is not None:
            raise RuntimeError('Gradient crossed frozen boundary: '+name)
    for component in ('heads_list.0.hm','heads_list.0.dim') + (
            ('roi_head.cls_layers','roi_head.reg_layers') if has_roi else ()):
        if not any(component in name and value>0 for name,value in gradients.items()):
            raise RuntimeError('No component gradient: '+component)
    start=perf_counter()
    optimizer.step()
    torch.cuda.synchronize()
    changes={k:float((v-changed_before[k]).detach().norm()) for k,v in active.items()}
    if not any(changes.values()):
        raise RuntimeError('No effective A5 optimizer update')
    return dict(exposures=record,gradients=gradients,changes=changes,
                optimizer_seconds=perf_counter()-start)


def save(path, model, optimizer, identity, phase, update, cuda=True):
    params=selected_parameters(model,DENSE+ROI)
    with path.open('xb') as f:
        torch.save(dict(identity=identity,phase=phase,update=update,
                        next_exposure=update*ACCUMULATION,optimizer=optimizer.state_dict(),
                        params={k:p.detach().cpu() for k,p in params.items()},rng=rng_state(cuda)),f)
        f.flush()
        os.fsync(f.fileno())
    path.with_suffix('.sha256').write_text(digest(path)+'\n')
    path.chmod(0o400)
    path.with_suffix('.sha256').chmod(0o400)


def restore(path,model,optimizer,identity,cuda=True):
    if digest(path)!=path.with_suffix('.sha256').read_text().strip():
        raise RuntimeError('A5 diagnostic checkpoint digest differs')
    trained=torch.load(str(path),map_location='cpu')
    if trained['identity']!=identity or trained['next_exposure']!=trained['update']*ACCUMULATION:
        raise RuntimeError('A5 checkpoint identity differs')
    params=selected_parameters(model,DENSE+ROI)
    if params.keys()!=trained['params'].keys():
        raise RuntimeError('A5 checkpoint parameter roster differs')
    with torch.no_grad():
        for k,p in params.items():
            p.copy_(trained['params'][k])
    configure_phase(model,trained['phase'])
    optimizer.load_state_dict(trained['optimizer'])
    state=trained['rng']
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'])
    if cuda:
        torch.cuda.set_rng_state_all(state['cuda'])
    return trained['update']


def metrics(group):
    return {d:{k:v for k,v in r.items() if k!='prediction'} for d,r in group.items()}


def emit(path, value):
    with path.open('x') as stream:
        json.dump(value,stream,indent=2,sort_keys=True,allow_nan=False)
        stream.write('\n')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--approval',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--restore-only',action='store_true')
    args=parser.parse_args()
    approval=approval_gate(args.approval)
    out=args.output.resolve()
    if ROOT not in out.parents or REPO in out.parents:
        parser.error('Use a new private directory under the build root')
    preflight=memory_preflight()
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    random.seed(SEED)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    folds,roster=audit()
    train=next(row['train'] for row in folds if row['holdout']==HELD)
    entries=[]
    for drive,frame in FRAMES:
        if drive not in train:
            raise RuntimeError('Selection includes a held-out drive')
        shard,receipt=roster[drive][frame]
        entries.append(dict(drive=drive,frame=frame,shard=shard,input_receipt_sha256=receipt,roi_seed=SEED))
    identity=dict(scope=approval['scope'],fold=HELD,entries=entries,checkpoint=smoke.CKPT,
                  revision=smoke.REV,approval_digest=digest(args.approval),limits=LIMITS)
    datasets={}
    if args.restore_only:
        second=out/'fresh-restore'
        second.mkdir(mode=0o700)
        model=initialize(second,entries[0],datasets)
        before=frozen_digest(model)
        optimizer=torch.optim.AdamW(selected_parameters(model,DENSE+ROI).values(),lr=LR,weight_decay=0)
        restored=restore(out/'update-0008.pt',model,optimizer,identity)
        assert restored==8 and frozen_digest(model)==before
        assert all(int(state['step']) in (4,8) for state in optimizer.state.values())
        emit(second/'complete.json',dict(status='PASS',update=restored,digest=digest(out/'update-0008.pt')))
        return

    out.mkdir(mode=0o700)
    model=initialize(out,entries[0],datasets)
    optimizer=torch.optim.AdamW(selected_parameters(model,DENSE+ROI).values(),lr=LR,weight_decay=0)
    baseline=evaluation(model,entries,datasets)
    phase1=configure_phase(model,1)
    assert sum(p.numel() for p in phase1.values())==485963
    unchanged=feasibility.frozen(model)
    post_config=evaluation(model,entries,datasets)
    for d in baseline:
        for key,v in baseline[d]['prediction'].items():
            if key=='pred_labels':
                np.testing.assert_array_equal(v,post_config[d]['prediction'][key])
            else:
                np.testing.assert_allclose(v,post_config[d]['prediction'][key],rtol=1e-5,atol=1e-6)
    combined_digest=frozen_digest(model)
    emit(out/'preflight.json',dict(resources=preflight,checkpoint=identity['checkpoint'],baseline=metrics(baseline)))
    for step in range(1,9):
        phase=1 if step<=4 else 2
        if step==5:
            phase2=configure_phase(model,phase)
            assert sum(p.numel() for p in phase2.values())==750163
        exposures=[entries[(ACCUMULATION*(step-1)+i)%len(entries)] for i in range(ACCUMULATION)]
        timed=diagnostic_update(model,optimizer,exposures,datasets,phase)
        if frozen_digest(model)!=combined_digest or (phase==1 and feasibility.frozen(model)!=unchanged):
            raise RuntimeError('Frozen parameter or buffer changed')
        timed.update(peak_allocated=torch.cuda.max_memory_allocated(),peak_reserved=torch.cuda.max_memory_reserved())
        emit(out/('update-%04d.json'%step),timed)
        if step in (4,8):
            quality=evaluation(model,entries,datasets) if step==8 else None
            if quality is not None:
                base_quality=metrics(baseline)
                observed=metrics(quality)
                old=np.mean([i for v in base_quality.values() for i in v['best_proposal_iou']])
                new=np.mean([i for v in observed.values() for i in v['best_proposal_iou']])
                count=lambda data,key:sum(v[key] for v in data.values())
                improved=((new-old>=.02 or count(observed,'matches')>count(base_quality,'matches')) and
                          count(observed,'fp')<=count(base_quality,'fp') and
                          count(observed,'matches')>=count(base_quality,'matches'))
                emit(out/'tiny-set-quality.json',dict(before=base_quality,after=observed,
                     best_iou_delta=float(new-old),pass_gate=bool(improved)))
            save(out/('update-%04d.pt'%step),model,optimizer,identity,phase,step)


if __name__=='__main__':
    main()
