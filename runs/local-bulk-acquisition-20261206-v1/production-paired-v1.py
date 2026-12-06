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

from bulk_io import file_hash, load, manifest, put_json, require, verify_complete, verify_file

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
    import copy
    import hashlib
    import spconv.pytorch as spconv
    from types import MethodType
    from contextlib import ExitStack
    from overlays.event_fusion import forward_without_event
    from cmht_target_smoke import smoke, torch, audit
    from cmht_persistent_benchmark import bounded_batches
    def clone(x):
        if torch.is_tensor(x):
            return x.detach().clone()
        if isinstance(x, spconv.SparseConvTensor):
            return spconv.SparseConvTensor(
                x.features.detach().clone(),
                x.indices.detach().clone(),
                x.spatial_shape,
                x.batch_size
            )
        if isinstance(x, dict):
            return {k: clone(v) for k, v in x.items()}
        if isinstance(x, list):
            return [clone(v) for v in x]
        if isinstance(x, tuple):
            return tuple(clone(v) for v in x)
        return copy.deepcopy(x)

    def stage_digest(x):
        h = hashlib.sha256()

        def visit(v):
            if isinstance(v, spconv.SparseConvTensor):
                visit(v.indices)
                visit(v.features)
                visit(list(v.spatial_shape))
                visit(v.batch_size)
            elif torch.is_tensor(v):
                visit(v.detach().cpu().numpy())
            elif isinstance(v, np.ndarray):
                h.update(str(v.dtype).encode())
                h.update(str(v.shape).encode())
                h.update(v.tobytes())
            elif isinstance(v, dict):
                for k in sorted(v):
                    h.update(str(k).encode())
                    visit(v[k])
            elif isinstance(v, (tuple, list)):
                for item in v:
                    visit(item)
            else:
                h.update(repr(v).encode())

        visit(x)
        return h.hexdigest()

    def common_inputs(batch):
        result = {}
        for k in (
            "points", "points_radar", "gt_boxes",
            "voxel_coords", "voxel_coords_radar",
            "voxels", "voxels_radar",
            "voxel_num_points", "voxel_num_points_radar"
        ):
            if k in batch:
                result[k] = batch[k]

        for k in ("images", "intrinsic", "extrinsic", "image_shape"):
            result[k] = {
                c: batch[k][c]
                for c in ("camera_0", "camera_1")
            }
        return stage_digest(result)


    def paired_forward(model, batch, paired, proposals):
        roi = model.lidar.roi_head

        require(model.lidar.module_list[-1] is roi,
                'ROI boundary differs')
        require(model.lidar.vfe.forward.__func__ is
                type(model.lidar.vfe).forward,
                'Native VFE required')

        required = (
            'rois', 'roi_scores', 'roi_labels',
            'multi_scale_3d_features',
            'multi_scale_3d_strides'
        )
        optional = (
            'has_class_labels', 'batch_cls_preds',
            'batch_box_preds', 'cls_preds_normalized',
            'batch_pred_labels', 'batch_index'
        )

        saved = {}

        def capture_stage(_, inputs):
            state = inputs[0]
            require(all(k in state for k in required),
                    'Missing shared range state')
            require(not saved, 'Duplicate range capture')
            saved.update({
                k: clone(state[k])
                for k in required + optional
                if k in state
            })

        handle = roi.register_forward_pre_hook(capture_stage)

        try:
            pred, _ = model(batch)
        finally:
            handle.remove()

        pred = clone(pred)
        s5_proposals = clone(proposals)
        shared_hash = stage_digest(saved)

        fusion = (
            roi.crossattention_head,
            roi.crossattention_pointhead
        )
        original = [m.forward for m in fusion]

        try:
            for part in fusion:
                part.forward = MethodType(
                    forward_without_event, part
                )

            smoke.load_data_to_gpu(paired)
            paired = model.camera.img_backbone(paired)
            paired = model.camera.thermal_backbone(paired)

            require('camera_2' not in paired['images'],
                    'Event input present')
            require(all(
                'camera_2' not in layer
                for layer in paired['image_features'].values()
                if isinstance(layer, dict)
            ), 'Event features present')

            paired.update(clone(saved))

            require(stage_digest({
                k: paired[k] for k in saved
            }) == shared_hash, 'Shared clone differs')

            fusion_audit = {}

            with ExitStack() as stack:
                audit.audit_fusion(
                    stack, roi.crossattention_head,
                    True, fusion_audit
                )
                paired = roi(paired)

            pred_e, _ = model.lidar(paired, end=True)

            for k in ('rois', 'roi_scores', 'roi_labels'):
                require(torch.equal(
                    s5_proposals[k], paired[k]
                ), 'Paired proposal mismatch: ' + k)

            require(stage_digest(saved) == shared_hash,
                    'Shared range state mutated')

            require(
                fusion_audit['before_gate']['camera_2']['nonzero'] == 0
                and
                fusion_audit['after_gate']['camera_2']['nonzero'] == 0,
                'Event gate is not zero'
            )

            paired_values = {
                'se_' + k: pred_e[0][k].detach().cpu().numpy()
                for k in ('pred_boxes', 'pred_scores', 'pred_labels')
            }

            paired_values.update({
                'se_' + k: paired[k].detach().cpu().numpy()
                for k in ('rois', 'roi_scores', 'roi_labels')
            })

        finally:
            for part, native in zip(fusion, original):
                part.forward = native
            proposals.clear()
            proposals.update(s5_proposals)

        return pred, paired_values, shared_hash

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
    require(output.name==args.mode and
            output.parent.name.startswith('private-m3-paired-v1-'),
            'Corrected outputs require a dedicated versioned root')
    plan={'mode':args.mode,'contract_sha256':CONTRACT,'frames':count,
          'numerical_version':'native-shared-stage-v1',
          'event_overlay_sha256':file_hash(REPO/'overlays/event_fusion.py'),
          'overlay_sha256':file_hash(REPO/'overlays/dsert.py'),
          'runner_sha256':file_hash(HERE/'production-paired-v1.py')}
    record=output/'run-plan.json'
    if record.exists():
        require(load(record)==plan,'Production resume configuration changed')
    else:
        put_json(record,plan)
    config_hashes={name:file_hash(Path(name)) for name in (smoke.CONFIG,smoke.cfg.DATA_CONFIG['_BASE_CONFIG_'])}
    if not (output/'resolved-config.json').exists():
        def plain(value):
            if isinstance(value,dict):
                return {k:plain(v) for k,v in value.items()}
            if isinstance(value,(list,tuple)):
                return [plain(v) for v in value]
            if isinstance(value,Path):
                return str(value)
            return value
        put_json(output/'resolved-config.json',dict(config=plain(smoke.cfg),files=config_hashes))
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
        upstream_receipt=load(raw/'complete.json')
        require(upstream_receipt['plan_sha256']==spec['plan_sha256'] and not ((raw/'complete.json').stat().st_mode & 0o222),
                'Input receipt mismatch')
        # A full byte-and-roster audit is a separate gate before the timed launcher.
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
        paired_ds=None
        if args.mode=='S5':
            paired_ds=smoke.DSERTTrainingDataset(
                smoke.cfg.DATA_CONFIG,smoke.cfg.CLASS_NAMES,
                str(raw),training=False,
                logger=smoke.common_utils.create_logger(rank=0))
            configure_dataset(paired_ds,Interventions(True,False))
            require(not paired_ds.training and paired_ds.sweep_count==[0,0],
                    'Paired dataset configuration differs')
            paired_indices={
                (r['sequence_name'],r['sample_idx']):i
                for i,r in enumerate(paired_ds.infos)}
            require(set(keys)<=set(paired_indices),
                    'Paired source identities differ')
        require(ds.sweep_count==[0,0] and not ds.training,'Expected zero sweeps and eval mode')
        indices={ (item['sequence_name'],item['sample_idx']):i for i,item in enumerate(ds.infos) }
        require(len(indices)==len(ds.infos) and set(keys)<=set(indices),'Missing or duplicate loader identities')
        if model is None:
            with torch.no_grad():
                model=build(smoke.cfg.MODEL,len(smoke.cfg.CLASS_NAMES),ds,switches)
                initialization=output/('checkpoint-coverage-{}'.format(os.getpid()))
                initialization.mkdir()
                smoke.coverage(model,references/'checkpoint_epoch_20.pth',initialization)
                coverage=load(initialization/'checkpoint-coverage.json')
                require(coverage['matched']==coverage['expected']==1320 and coverage['parameter_count']==121712405,
                        'Original checkpoint state count differs')
                require(audit.parity.digest(model.state_dict())==expected_digest,'Checkpoint state differs')
                model.cuda().eval()
                require(all(x.dtype==torch.float32 for x in model.parameters()),'Expected FP32 parameters')
                def observe(_,inputs,value):
                    proposals.update({key:value[key].detach() for key in ('rois','roi_scores','roi_labels')})
                model.lidar.roi_head.register_forward_hook(observe)
        def prepare(key):
            from convert_cmht_geometry import rotation, vector
            row=ds.infos[indices[key]]
            ann=row['annos']
            boxes=np.asarray(ann['gt_boxes_livox'])[:,:7]
            names=np.asarray(ann['name'],dtype=str)
            cloud=np.load(str(raw/'processed_data'/row['sensor']['livox_path']),allow_pickle=False)
            points=np.column_stack([cloud[k] for k in ('x','y','z')])
            require(np.isfinite(points).all() and np.isfinite(boxes).all() and len(boxes)==len(names),
                    'Invalid raw points or annotations')
            originals=row.get('cmht_original')
            rotations=np.asarray([vector(o['psr']['rotation']) for o in originals],dtype=float).reshape(-1,3) \
                       if originals is not None else np.column_stack((np.zeros((len(boxes),2)),boxes[:,6]))
            sizes=boxes[:,3:6].astype(np.float64)/2
            density=[]
            for center,half,angles in zip(boxes[:,:3],sizes,rotations):
                matrix=rotation(angles)
                world_extent=np.abs(matrix) @ half
                offsets=points-center
                nearby=offsets[(np.abs(offsets)<=world_extent+1e-6).all(axis=1)]
                density.append(np.count_nonzero((np.abs(nearby @ matrix)<=half+1e-6).all(axis=1)))
            gt=dict(gt_boxes=boxes,gt_names=names,gt_roll_pitch_yaw=rotations,
                    gt_lidar_points=np.asarray(density,dtype=np.int64))
            batch=ds.collate_batch([ds[indices[key]]])
            require(batch['batch_size']==1 and int(batch['frame_id'][0])==key[1],'Batch identity differs')
            require(set(batch['images'])==({'camera_0','camera_1'} if switches.suppress_event
                                           else {'camera_0','camera_1','camera_2'}),'Event policy mismatch')
            if switches.suppress_radar:
                require(batch['points_radar'].shape==(0,5) and 'voxels_radar' not in batch,'Radar policy mismatch')
            require(all(np.isfinite(x).all() for x in batch['images'].values()),'Invalid images')
            paired=None
            if paired_ds is not None:
                paired=paired_ds.collate_batch(
                    [paired_ds[paired_indices[key]]])
                require(int(paired['frame_id'][0])==key[1],
                        'Paired frame identity differs')
                require(set(paired['images'])=={'camera_0','camera_1'},
                        'Paired camera policy differs')
                require(common_inputs(batch)==common_inputs(paired),
                        'Paired common inputs differ')
            return batch,gt,paired
        pending=[k for k in keys if '{}/{}'.format(*k) not in frames]
        if args.pilot:
            pilot_limit = 4 if args.mode=='CMHT' else (
                16 if number==shards[0]['shard'] else 4)
            pending=[k for k in keys[:pilot_limit]
                     if '{}/{}'.format(*k) not in frames]
        if args.check_next:
            require(args.mode=='SE' and pending,'Expected one unverified SE diagnostic frame')
            pending=pending[:1]
        counters=Counter()
        input_receipt_digest=file_hash(raw/'complete.json')
        torch.cuda.reset_peak_memory_stats()
        pilot_started=perf_counter()
        with torch.no_grad():
            for key,(batch,gt,paired),wait in bounded_batches(pending,prepare,args.prefetch):
                proposals.clear()
                started=perf_counter()
                smoke.load_data_to_gpu(batch)
                torch.cuda.synchronize()
                forward_started=perf_counter()
                paired_values={}
                shared_hash=None
                if args.mode=='S5':
                    pred,paired_values,shared_hash=paired_forward(
                        model,batch,paired,proposals)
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
                if args.mode=='SE':
                    s5=output.parent/'S5'/('shard-%02d'%number)
                    source_record=load(s5/'frames.json')['{}/{}'.format(*key)]
                    verify_file(s5/source_record['artifact'],source_record)
                    with np.load(str(s5/source_record['artifact']),allow_pickle=False) as other:
                        require(np.array_equal(values['roi_labels'],other['roi_labels']),'S5/SE proposal classes differ')
                        for label in ('rois','roi_scores'):
                            passed=np.isclose(values[label],other[label],rtol=1e-5,atol=1e-6)
                            if not np.all(passed):
                                diagnostic=output/('proposal-mismatch-{}.npz'.format(os.getpid()))
                                np.savez_compressed(str(diagnostic),original_key=np.asarray(key,dtype=str),
                                                    actual=values[label],reference=other[label],inside_tolerance=passed)
                                for idx in zip(*np.where(~passed)):
                                    print(dict(frame=key,tensor=label,index=idx,actual=float(values[label][idx]),
                                               reference=float(other[label][idx]),rtol=1e-5,atol=1e-6),flush=True)
                                np.testing.assert_allclose(values[label],other[label],rtol=1e-5,atol=1e-6)
                if paired_values:
                    require(all(np.isfinite(v).all()
                                for v in paired_values.values()),
                            'Nonfinite paired output')
                    if key==('Clear/2025_04_15_08_25_27',67):
                        reference=references/'suppression-v1-SE-fixture-fix/private-outputs.npz'
                        with np.load(str(reference),allow_pickle=False) as prior:
                            for name,value in paired_values.items():
                                old=prior[name[3:]]
                                require(value.shape==old.shape,
                                        'Paired smoke shape differs')
                                if 'labels' in name:
                                    np.testing.assert_array_equal(value,old)
                                else:
                                    np.testing.assert_allclose(
                                        value,old,rtol=1e-5,atol=1e-6)
                    values.update(paired_values)
                values.update(gt)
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
                    paired_proposals_exact=bool(paired_values),
                    shared_range_sha256=shared_hash,
                    numerical_version='native-shared-stage-v1',
                    se_suppression=vars(Interventions(True,False))
                        if paired_values else None,
                                                   queue_s=wait,total_s=perf_counter()-started,
                                                   input_shard_receipt_sha256=input_receipt_digest,
                                                   input_valid=True, output_valid=True,
                                                   proposal_reference_checked=bool(baseline or args.mode=='SE'))
                put_json(journal,frames,True)
                counters['forwards']+=1
                if counters['forwards']%25==0:
                    print(dict(event='progress',mode=args.mode,shard=number,frames=total+len(frames),
                               elapsed=perf_counter()-starts,peak_allocated=torch.cuda.max_memory_allocated(),
                               peak_reserved=torch.cuda.max_memory_reserved()),flush=True)
        if args.check_next:
            print(dict(event='diagnostic_pass',frame=pending[0],shard=number),flush=True)
            require(audit.parity.digest(model.state_dict())==expected_digest,'Frozen digest differs')
            return
        if args.pilot:
            require(len(frames)==min(pilot_limit,len(keys)),
                    'Pilot roster mismatch')
            require(audit.parity.digest(model.state_dict())==expected_digest,
                    'Pilot frozen digest differs')
            total+=len(frames)
            print(dict(event='pilot_shard',mode=args.mode,shard=number,
                       frames=len(frames),new_forwards=counters['forwards'],
                       wall_s=perf_counter()-pilot_started,
                       peak_allocated=torch.cuda.max_memory_allocated(),
                       peak_reserved=torch.cuda.max_memory_reserved()),flush=True)
            continue
        require(len(frames)==len(keys) and audit.parity.digest(model.state_dict())==expected_digest,
                'Output coverage or frozen digest differs')
        files={row['artifact']:{'size':row['size'],'sha256':row['sha256']} for row in frames.values()}
        files['frames.json']=dict(size=journal.stat().st_size,sha256=file_hash(journal))
        put_json(dest/'complete.json',dict(frames=len(keys),files=files,plan_sha256=spec['plan_sha256'],
                                          frozen_state=expected_digest))
        (dest/'complete.json').chmod(0o400)
        verify_complete(dest,spec['plan_sha256'])
        total+=len(keys)
        print(dict(shard=number,frames=len(keys),**counters),flush=True)
    if args.pilot:
        expected_pilot=36 if args.mode=='CMHT' else 20
        require(total==expected_pilot,'Pilot total differs')
        print(dict(event='pilot_complete',mode=args.mode,
                   frames=total,elapsed=perf_counter()-starts),flush=True)
        return
    require(total==count,'Total predictions differ from contract')
    print(dict(mode=args.mode,frames=count,elapsed=perf_counter()-starts),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--mode',choices=['S5','SE','SER','CMHT'],required=True)
    p.add_argument('--prefetch',type=int,choices=[0,2],default=2)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--execute',action='store_true')
    p.add_argument('--check-next',action='store_true')
    p.add_argument('--pilot',action='store_true')
    args=p.parse_args()
    if args.mode=='SE' or args.check_next:
        p.error('SE is generated jointly with S5')
    if args.mode=='S5' and args.prefetch!=0:
        p.error('Paired production requires depth zero')
    if args.pilot and args.check_next:
        p.error('Pilot and single-frame diagnostic cannot be combined')
    shards,count=expected(args)
    if args.execute:
        execute(args,shards,count)
    else:
        print(dict(mode=args.mode,frames=count,shards=[s['shard'] for s in shards],prefetch=args.prefetch))
