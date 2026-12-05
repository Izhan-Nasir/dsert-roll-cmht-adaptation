"""Frozen production inference entry point. Execution requires a later approval."""
import argparse
from collections import Counter
import fcntl
from io import BytesIO
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

from bulk_io import load, manifest, put_json, require, verify_complete, verify_file

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO),str(REPO/'scripts')]
HERE = Path(__file__).resolve().parent
PRIVATE = Path.home()/'dsert-build/private-bulk-acquisition-20261206-v1'
CONTRACT = '8b2d0cddeb5e07bda8ba25588820f89d2c4dc638354e699dddd799248a7fa488'


def expected(args):
    manifest(HERE/'scoring-contract-v1.json',CONTRACT)
    budget = load(REPO/'runs/local-source-annotation-contract-20261206-v1/bulk-budget.json')
    shards = [s for s in budget['shards'] if s['dataset']==('target' if args.mode=='CMHT' else 'source')]
    count = 8996 if args.mode=='CMHT' else 352
    require(sum(s['frames'] for s in shards)==count,'Production roster mismatch')
    return shards,count


def execute(args, shards, count):
    import numpy as np
    from cmht_target_smoke import smoke, torch, audit
    from cmht_persistent_benchmark import bounded_batches
    from overlays.dsert import build, configure_dataset, Interventions, _forward_with_suppression

    source=Path(os.environ['DETECTOR_SOURCE']).resolve()
    require(source in Path(smoke.al3d_det.__file__).resolve().parents,'Unexpected detector checkout')
    require(subprocess.check_output(['git','-C',str(source),'rev-parse','HEAD']).decode().strip()==smoke.REV,
            'Detector revision differs')
    os.chdir(str(source/'detection/tools'))
    smoke.cfg_from_yaml_file(smoke.CONFIG,smoke.cfg)
    for name in (smoke.CONFIG,smoke.cfg.DATA_CONFIG['_BASE_CONFIG_']):
        require(Path(name).read_bytes()==subprocess.check_output(
            ['git','-C',str(source),'show','HEAD:detection/tools/'+name]),'Upstream configuration differs')
    smoke.cfg.ROOT_DIR=source/'detection'
    smoke.cfg.TAG=Path(smoke.CONFIG).stem
    smoke.cfg.EXP_GROUP_PATH='det_model_cfgs/dsert'
    np.random.seed(1024)
    torch.manual_seed(1024)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    output=args.output.resolve()
    require((Path.home()/'dsert-build') in output.parents and PRIVATE not in output.parents,
            'Predictions must use a distinct private run root')
    output.mkdir(mode=0o700,parents=True,exist_ok=True)
    lock=(output/'production.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    plan={'mode':args.mode,'prefetch':args.prefetch,'contract_sha256':CONTRACT,'frames':count}
    record=output/'run-plan.json'
    if record.exists():
        require(load(record)==plan,'Production resume configuration changed')
    else:
        put_json(record,plan)
    expected_digest=load(REPO/'runs/local-suppression-verification-20261206-v1/S5-audit.json')['state_before']
    references=Path.home()/'dsert-build/private-source-smoke-20261206-v1'
    target_refs=Path.home()/'dsert-build/private-cmht-geometry-20261206-v1/target-smoke-v1'
    model=None
    proposals={}
    starts=perf_counter()
    total=0
    for spec in shards:
        number=spec['shard']
        raw=PRIVATE/('shard-%02d'%number)
        verify_complete(raw,spec['plan_sha256'])
        roster=load(raw/'frame-ids.json')
        if args.mode=='CMHT':
            drive=spec['drive']
            keys=[(drive,f) for f in roster['eligible']]
        else:
            keys=[(sequence,f) for sequence,ids in roster.items() for f in ids]
            keys.sort()
        require(len(keys)==len(set(keys))==spec['frames'],'Prediction shard roster differs')
        dest=output/('shard-%02d'%number)
        dest.mkdir(mode=0o700,exist_ok=True)
        journal=dest/'frames.json'
        frames=load(journal) if journal.exists() else {}
        require(set(frames)<=set('{}/{}'.format(*key) for key in keys),'Unknown completed prediction frame')
        for row in frames.values():
            verify_file(dest/row['artifact'],row)
        if (dest/'complete.json').exists():
            sealed=verify_complete(dest,spec['plan_sha256'])
            require(sealed['frames']==len(keys)==len(frames),'Completed prediction roster differs')
            total+=len(frames)
            continue
        switches=Interventions(args.mode!='S5',args.mode=='SER' or
                               (args.mode=='CMHT' and drive!='dusk_clear_0'))
        ds=smoke.DSERTTrainingDataset(smoke.cfg.DATA_CONFIG,smoke.cfg.CLASS_NAMES,str(raw),training=False,
                                      logger=smoke.common_utils.create_logger(rank=0))
        configure_dataset(ds,switches)
        require(ds.sweep_count==[0,0] and not ds.training,'Expected zero sweeps and eval mode')
        indices={ (item['sequence_name'],item['sample_idx']):i for i,item in enumerate(ds.infos) }
        require(len(indices)==len(ds.infos) and set(keys)<=set(indices),'Missing or duplicate loader identities')
        if model is None:
            with torch.no_grad():
                model=build(smoke.cfg.MODEL,len(smoke.cfg.CLASS_NAMES),ds,switches)
                initialization=output/('checkpoint-coverage-{}'.format(os.getpid()))
                initialization.mkdir()
                smoke.coverage(model,references/'checkpoint_epoch_20.pth',initialization)
                require(audit.parity.digest(model.state_dict())==expected_digest,'Checkpoint state differs')
                model.cuda().eval()
                require(all(x.dtype==torch.float32 for x in model.parameters()),'Expected FP32 parameters')
                def observe(_,inputs,value):
                    proposals.update({key:value[key].detach() for key in ('rois','roi_scores','roi_labels')})
                model.lidar.roi_head.register_forward_hook(observe)
        def prepare(key):
            batch=ds.collate_batch([ds[indices[key]]])
            require(batch['batch_size']==1 and int(batch['frame_id'][0])==key[1],'Batch identity differs')
            require(set(batch['images'])==({'camera_0','camera_1'} if switches.suppress_event
                                           else {'camera_0','camera_1','camera_2'}),'Event policy mismatch')
            if switches.suppress_radar:
                require(batch['points_radar'].shape==(0,5) and 'voxels_radar' not in batch,'Radar policy mismatch')
            require(all(np.isfinite(x).all() for x in batch['images'].values()),'Invalid images')
            return batch
        pending=[k for k in keys if '{}/{}'.format(*k) not in frames]
        counters=Counter()
        with torch.no_grad():
            for key,batch,wait in bounded_batches(pending,prepare,args.prefetch):
                proposals.clear()
                started=perf_counter()
                smoke.load_data_to_gpu(batch)
                torch.cuda.synchronize()
                forward_started=perf_counter()
                if args.mode=='S5':
                    pred,_=model(batch)
                else:
                    pred,_=_forward_with_suppression(model,batch,switches)
                torch.cuda.synchronize()
                forward=perf_counter()-forward_started
                require(len(pred)==1 and set(proposals)=={'rois','roi_scores','roi_labels'},'Malformed output')
                values={name:pred[0][name].detach().cpu().numpy() for name in ('pred_boxes','pred_scores','pred_labels')}
                values.update({name:value.cpu().numpy() for name,value in proposals.items()})
                require(all(np.isfinite(x).all() for x in values.values()),'Nonfinite detector output')
                baseline=None
                if args.mode=='CMHT' and key[1]=={'dusk_clear_0':90,'night_rain_0':0,'night_rain_1':0,'night_rain_2':326}[key[0]]:
                    baseline=target_refs/key[0]/'private-outputs.npz'
                elif key==('Clear/2025_04_15_08_25_27',67):
                    baseline=references/('suppression-v1-S5' if args.mode=='S5' else
                                         'suppression-v1-'+args.mode+'-fixture-fix')/'private-outputs.npz'
                if baseline is not None:
                    with np.load(str(baseline),allow_pickle=False) as reference:
                        for name,value in values.items():
                            prior=reference[name]
                            require(value.shape==prior.shape,'Reference shape differs')
                            if 'labels' in name:
                                np.testing.assert_array_equal(value,prior)
                            else:
                                np.testing.assert_allclose(value,prior,rtol=1e-5,atol=1e-6)
                name='{:05d}.npz'.format(indices[key])
                with BytesIO() as stream:
                    np.savez_compressed(stream,**values)
                    artifact=stream.getvalue()
                from bulk_io import atomic, digest
                if (dest/name).exists():
                    verify_file(dest/name,dict(size=len(artifact),sha256=digest(artifact)))
                else:
                    atomic(dest/name,artifact)
                frames['{}/{}'.format(*key)]=dict(artifact=name,size=len(artifact),sha256=digest(artifact),
                                                   suppression=vars(switches),forward_s=forward,
                                                   queue_s=wait,total_s=perf_counter()-started)
                put_json(journal,frames,True)
                counters['forwards']+=1
        require(len(frames)==len(keys) and audit.parity.digest(model.state_dict())==expected_digest,
                'Output coverage or frozen digest differs')
        files={row['artifact']:{'size':row['size'],'sha256':row['sha256']} for row in frames.values()}
        from bulk_io import file_hash
        files['frames.json']=dict(size=journal.stat().st_size,sha256=file_hash(journal))
        put_json(dest/'complete.json',dict(frames=len(keys),files=files,plan_sha256=spec['plan_sha256'],
                                          frozen_state=expected_digest))
        (dest/'complete.json').chmod(0o400)
        verify_complete(dest,spec['plan_sha256'])
        total+=len(keys)
        print(dict(shard=number,frames=len(keys),**counters),flush=True)
    require(total==count,'Total predictions differ from contract')
    print(dict(mode=args.mode,frames=count,elapsed=perf_counter()-starts),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--mode',choices=['S5','SE','SER','CMHT'],required=True)
    p.add_argument('--prefetch',type=int,choices=[0,2],default=2)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--execute',action='store_true')
    args=p.parse_args()
    shards,count=expected(args)
    if args.execute:
        execute(args,shards,count)
    else:
        print(dict(mode=args.mode,frames=count,shards=[s['shard'] for s in shards],prefetch=args.prefetch))
