"""Gated A3/A4 native-objective feasibility runner."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import random
import subprocess
import sys
from time import perf_counter
from contextlib import ExitStack

import numpy as np
import torch

from folds import audit, schedule, digest, load, INPUT, REPO, CONTRACT_SHA
from checkpointing import save_chunk

sys.path[:0]=[str(REPO),str(REPO/'scripts')]
from overlays.dsert import Interventions, configure_dataset, build
from overlays.dsert_adaptation import configure, native_loss

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('recipe',str(
    REPO/'runs/local-m3-20261206-v1/adaptation_recipe.py'))
recipe=importlib.util.module_from_spec(spec)
spec.loader.exec_module(recipe)
import cmht_target_smoke as target
smoke=target.smoke


def frozen(model):
    trainable={n for n,p in model.named_parameters() if p.requires_grad}
    return target.audit.parity.digest({n:v for n,v in model.state_dict().items() if n not in trainable})


def prepare_batch(datasets,entry,held):
    if entry['drive']==held:
        raise ValueError('Held-out exposure')
    drive=entry['drive']
    number=entry['shard']
    if number not in datasets:
        path=INPUT/('shard-%02d'%number)
        if digest(path/'complete.json')!=entry['input_receipt_sha256']:
            raise ValueError('Input receipt differs')
        receipt=load(path/'complete.json')
        label='processed_data/{}/label.pkl'.format(drive)
        if digest(path/label)!=receipt['files'][label]['sha256']:
            raise ValueError('Selected label file differs from seal')
        ds=smoke.DSERTTrainingDataset(smoke.cfg.DATA_CONFIG,smoke.cfg.CLASS_NAMES,str(path),
                      training=False,logger=smoke.common_utils.create_logger(rank=0))
        if ds.sweep_count!=[0,0] or {r['sequence_name'] for r in ds.infos}!={drive}:
            raise ValueError('Shard opened with unexpected frame roster')
        flags=Interventions(True,drive!='dusk_clear_0')
        configure_dataset(ds,flags)
        # Identity augmentation and no recursive dataset retries. Keep the
        # native training processor's masking, point shuffle and voxel cap.
        ds.data_processor.training=True
        ds.data_processor.mode='train'
        datasets[number]=(ds,flags,{r['sample_idx']:i for i,r in enumerate(ds.infos)},path,receipt)
    ds,flags,lookup,path,receipt=datasets[number]
    meta=ds.infos[lookup[entry['frame']]]
    for sensor,name in meta['sensor'].items():
        if not sensor.endswith('_path'):
            continue
        relative='processed_data/'+name
        if digest(path/relative)!=receipt['files'][relative]['sha256']:
            raise ValueError('Selected sensor file differs')
    np.random.seed(entry['roi_seed'])
    batch=ds.collate_batch([ds[lookup[entry['frame']]]])
    if int(batch['frame_id'][0])!=entry['frame'] or set(batch['images'])!={'camera_0','camera_1'}:
        raise ValueError('Batch or event modality does not match the schedule')
    if flags.suppress_radar and (batch['points_radar'].shape!=(0,5) or 'voxels_radar' in batch):
        raise ValueError('Suppressed radar tensor unexpectedly populated')
    return ds,batch,flags


def loss_with_suppression_checks(model,batch,flags):
    calls={}
    zeros={}
    lidar=model.lidar
    fusion=lidar.roi_head.crossattention_head
    def called(key):
        def observe(*_):
            calls[key]=calls.get(key,0)+1
        return observe
    def gate(_,args,out):
        zeros['event_before']=int(torch.count_nonzero(args[0][:,2]))
        zeros['event_after']=int(torch.count_nonzero(out[:,2]))
    def dense(_,args):
        zeros['radar_dense']=int(torch.count_nonzero(args[0][:,:lidar.backbone2d_radar.num_bev_features]))
    def sparse(index):
        def observed(_,args):
            tensor=args[0]
            zeros['radar_sparse_{}'.format(index)]=int(torch.count_nonzero(tensor[:,tensor.shape[1]//2:]))
        return observed
    with ExitStack() as stack:
        for attr in ('img_backbone','thermal_backbone','event_backbone'):
            stack.callback(getattr(model.camera,attr).register_forward_pre_hook(called(attr)).remove)
        for attr in ('vfe_radar','backbone3d_radar','map_to_bev_radar','backbone2d_radar'):
            stack.callback(getattr(lidar,attr).register_forward_pre_hook(called(attr)).remove)
        stack.callback(fusion.cam_attn.register_forward_hook(gate).remove)
        stack.callback(lidar.backbone2d_radar.fusion.register_forward_pre_hook(dense).remove)
        for idx,part in enumerate(lidar.lidar_radar_union.projector_list):
            stack.callback(part.register_forward_pre_hook(sparse(idx)).remove)
        value=native_loss(model,batch,flags)
    if calls.get('event_backbone',0) or any(calls.get(k,0)!=1 for k in ('img_backbone','thermal_backbone')):
        raise ValueError('Unexpected camera backbone execution')
    if any(calls.get(k,0)!=int(not flags.suppress_radar)
           for k in ('vfe_radar','backbone3d_radar','map_to_bev_radar','backbone2d_radar')):
        raise ValueError('Unexpected radar backbone execution')
    if zeros.get('event_before')!=0 or zeros.get('event_after')!=0:
        raise ValueError('Event contribution is not exactly zero')
    if flags.suppress_radar and (len([k for k in zeros if k.startswith('radar_')])!=6 or
                                 any(v for k,v in zeros.items() if k.startswith('radar_'))):
        raise ValueError('Radar contribution is not exactly zero')
    return value,dict(module_calls=calls,nonzero_counts=zeros)


def update(model,optimizer,entries,datasets,held):
    if len(entries)!=recipe.ACCUMULATION:
        raise ValueError('Expected four batch-one exposures')
    optimizer.zero_grad()
    start_before=frozen(model)
    initial={n:p.detach().clone() for n,p in model.named_parameters() if p.requires_grad}
    effective={name:model.get_submodule(name).weight.detach().clone() for name in recipe.PATHS}
    records=[]
    for entry in entries:
        prep=perf_counter()
        _,batch,flags=prepare_batch(datasets,entry,held)
        smoke.load_data_to_gpu(batch)
        torch.cuda.synchronize()
        begin=perf_counter()
        (value,components,_),suppression=loss_with_suppression_checks(model,batch,flags)
        loss=value['loss']
        torch.cuda.synchronize()
        fwd=perf_counter()
        if not torch.isfinite(loss).item() or loss.dtype!=torch.float32:
            raise ValueError('Native loss is nonfinite or not FP32')
        (loss/recipe.ACCUMULATION).backward()
        torch.cuda.synchronize()
        detail={k:float(v) for k,v in components.items() if np.isscalar(v) or torch.is_tensor(v) and v.numel()==1}
        if not all(np.isfinite(v) for v in detail.values()):
            raise ValueError('Native loss component is nonfinite')
        records.append(dict(exposure=entry,flags=vars(flags),suppression=suppression,loss=float(loss.detach()),components=detail,
                            prep_s=begin-prep,forward_s=fwd-begin,backward_s=perf_counter()-fwd))
    gradient={}
    for name,p in model.named_parameters():
        if p.requires_grad:
            if p.grad is None or not torch.isfinite(p.grad).all().item():
                raise ValueError('Missing or nonfinite selected gradient: '+name)
            gradient[name]=float(p.grad.norm())
        elif p.grad is not None:
            raise ValueError('Unexpected frozen gradient: '+name)
    start=perf_counter()
    optimizer.step()
    torch.cuda.synchronize()
    changed={n:float((p-initial[n]).detach().norm()) for n,p in model.named_parameters() if p.requires_grad}
    effective_changes={name:float((model.get_submodule(name).weight.detach()-before).norm())
                       for name,before in effective.items()}
    for path in recipe.PATHS:
        if effective_changes[path]<=0:
            raise ValueError('Selected matrix has no effective update: '+path)
    if frozen(model)!=start_before:
        raise ValueError('Frozen parameter or buffer changed')
    return dict(records=records,gradient_norm=gradient,parameter_change_norm=changed,
                effective_weight_change_norm=effective_changes,optimizer_s=perf_counter()-start,peak_allocated=torch.cuda.max_memory_allocated(),
                peak_reserved=torch.cuda.max_memory_reserved())


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--held',required=True,choices=recipe.DRIVES)
    p.add_argument('--method',required=True,choices=('A3','A4'))
    p.add_argument('--approval',required=True,type=Path)
    p.add_argument('--output',required=True,type=Path)
    args=p.parse_args()
    approval=load(args.approval)
    if approval.get('shared_stage_formally_confirmed') is not True or approval.get('scope')!='one_m4_update_per_method':
        p.error('Missing documented shared-stage and bounded M4 approvals')
    source=Path(os.environ['DETECTOR_SOURCE']).resolve()
    if subprocess.check_output(['git','-C',str(source),'rev-parse','HEAD']).decode().strip()!=smoke.REV:
        p.error('Wrong detector checkout')
    output=args.output.resolve()
    if Path.home()/'dsert-build' not in output.parents or REPO in output.parents:
        p.error('Choose a new private run path')
    output.mkdir(mode=0o700)
    os.chdir(str(source/'detection/tools'))
    smoke.cfg_from_yaml_file(smoke.CONFIG,smoke.cfg)
    for filename in (smoke.CONFIG,smoke.cfg.DATA_CONFIG['_BASE_CONFIG_']):
        if Path(filename).read_bytes()!=subprocess.check_output(['git','-C',str(source),'show','HEAD:detection/tools/'+filename]):
            raise ValueError('Pinned configuration changed')
    smoke.cfg.ROOT_DIR=source/'detection'
    smoke.cfg.TAG=Path(smoke.CONFIG).stem
    smoke.cfg.EXP_GROUP_PATH='det_model_cfgs/dsert'
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    random.seed(recipe.SEED)
    np.random.seed(recipe.SEED)
    torch.manual_seed(recipe.SEED)
    folds,grouped=audit()
    selected=schedule(folds,grouped,args.held,4)
    datasets={}
    # Use eval preprocessing for the A4 zero-update prediction check,
    # then enable the native train processor when fetching update frames.
    ds,_,flags=prepare_batch(datasets,selected[0],args.held)
    ds.data_processor.training=False
    ds.data_processor.mode='test'
    model=build(smoke.cfg.MODEL,len(smoke.cfg.CLASS_NAMES),ds,flags)
    weights=Path.home()/'dsert-build/private-source-smoke-20261206-v1/checkpoint_epoch_20.pth'
    smoke.coverage(model,weights,output)
    coverage=load(output/'checkpoint-coverage.json')
    if coverage['matched']!=1320 or coverage['parameter_count']!=121712405:
        raise ValueError('Original checkpoint coverage differs')
    model.cuda().eval()
    def same_frame_prediction():
        with torch.no_grad():
            data=ds.collate_batch([ds[next(i for i,r in enumerate(ds.infos) if r['sample_idx']==selected[0]['frame'])]])
            smoke.load_data_to_gpu(data)
            pred,_=model(data)
            return {k:v.detach().cpu().numpy() for k,v in pred[0].items() if k.startswith('pred_')}
    native=same_frame_prediction() if args.method=='A4' else None
    initial_matrices={name:model.get_submodule(name).weight.detach().clone() for name in recipe.PATHS}
    params=recipe.prepare_parameters(model,args.method)
    if not all(torch.equal(before,model.get_submodule(name).weight)
               for name,before in initial_matrices.items()):
        raise ValueError('Adaptation initialization changed effective weights')
    if native is not None:
        corrected=same_frame_prediction()
        for key,expected in native.items():
            if key.endswith('labels'):
                np.testing.assert_array_equal(expected,corrected[key])
            else:
                np.testing.assert_allclose(corrected[key],expected,rtol=1e-5,atol=1e-6)
    configure(model)
    ds.data_processor.training=True
    ds.data_processor.mode='train'
    optimizer=torch.optim.AdamW(params,lr=recipe.LR,weight_decay=0)
    torch.cuda.reset_peak_memory_stats()
    result=update(model,optimizer,selected,datasets,args.held)
    identity=dict(method=args.method,holdout=args.held,schedule=selected,contract=CONTRACT_SHA,
                  checkpoint_sha256=smoke.CKPT,upstream=smoke.REV,config_sha256=digest(Path(smoke.CONFIG)),
                  base_config_sha256=digest(Path(smoke.cfg.DATA_CONFIG['_BASE_CONFIG_'])),
                  frozen_digest=frozen(model),torch=torch.__version__,gpu=torch.cuda.get_device_name(0),
                  code_sha256={name:digest(path) for name,path in [('runner',Path(__file__).resolve()),
                    ('overlay',REPO/'overlays/dsert_adaptation.py'),('recipe',Path(spec.origin))]})
    save_chunk(output/'update-0001.pt',model,optimizer,1,identity)
    smoke.write_receipt(output/'result.json',dict(identity=identity,**result))


if __name__=='__main__':
    main()
