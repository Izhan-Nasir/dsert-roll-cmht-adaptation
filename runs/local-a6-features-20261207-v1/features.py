"""Frozen A6 runtime hook probe. Save per-frame evidence even at parity stop."""
from contextlib import ExitStack
import json
import os
from pathlib import Path
import sys
from time import perf_counter

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[1]
sys.path.insert(0,str(HERE.parent/'local-a5-cpu-audit-20261207-v1'))
import gpu_diagnostic as g
from overlays.dsert import Interventions, configure_dataset
from scipy.spatial.transform import Rotation

np,torch=g.np,g.torch
PLAN=HERE.parent/'local-a7-a6-20261207-v1'
ROOT=g.ROOT
BULK=ROOT/'private-bulk-acquisition-20261206-v1'
INPUTS=ROOT/'private-M3-sealed-v1-W6eREP/inputs/scoring-inputs.json'
SPARSE={
'conv1':(1,1,16,(41,768,384)),
'conv2':(2,2,32,(21,384,192)),
'conv3':(4,4,64,(11,192,96)),
'conv4':(8,8,128,(5,96,48)),
'conv_out':(8,16,128,(2,96,48)),
}
LOW=(0.,-76.8,-2.)
VOXEL=(.2,.2,.15)


def summarize(x):
    if not len(x):
        return dict(sites=0)
    assert torch.isfinite(x).all()
    return dict(sites=len(x),mean=x.mean(0).tolist(),variance=x.var(0,unbiased=False).tolist(),
        norm_mean=float(x.norm(dim=1).mean()),zero_fraction=float((x==0).float().mean()))


def observation(x,indices,spatial,xy,z,objects):
    coords=indices[:,[2,1,0]] if z else indices[:,[1,0]]
    step=x.new_tensor((xy,xy,z) if z else (xy,xy))
    anchor=x.new_tensor(LOW[:len(step)])
    cell=(coords.to(x.dtype)+.5)*x.new_tensor(VOXEL[:len(step)])*step+anchor
    active=x.abs().any(dim=1) if not z else torch.ones(len(x),dtype=torch.bool,device=x.device)
    inside_any=torch.zeros_like(active)
    obj=[]
    for b,rot in objects:
        if z:
            local=(cell-x.new_tensor(b[:3]))@x.new_tensor(rot)
            hit=(local.abs()<=x.new_tensor(b[3:6]/2)).all(dim=1)
        else:
            delta=cell-x.new_tensor(b[:2])
            local=delta@x.new_tensor(rot[:2,:2])
            hit=(local.abs()<=x.new_tensor(b[3:5]/2)).all(dim=1)
        inside_any|=hit
        obj.append(summarize(x[hit&active]))
    return dict(shape=list(x.shape),grid=list(spatial),xy_stride=xy,z_stride=z,
                occupancy=float(active.sum())/int(np.prod(spatial)),all_sites=summarize(x),
                occupied=summarize(x[active]),object_sites=obj,background=summarize(x[active&~inside_any]))


def hook(stack,module,action,pre=False):
    handle=(module.register_forward_pre_hook(action) if pre else module.register_forward_hook(action))
    stack.callback(handle.remove)


def compare(values,old):
    outcome={}
    for k,v in values.items():
        a=old[k]
        shape=v.shape==a.shape
        same=shape and np.array_equal(v,a)
        passed=shape and np.isfinite(v).all() and (same if 'labels' in k else np.allclose(v,a,rtol=1e-5,atol=1e-6))
        worst=float(np.max(np.abs(v.astype(float)-a))) if shape and v.size else (None if not shape else 0.)
        outcome[k]=dict(observed_shape=list(v.shape),reference_shape=list(a.shape),exact=same,
                        max_abs=worst,passed=bool(passed))
    return outcome


def main(stage,out):
    roster=g.load(PLAN/'a6-roster.json')
    assert roster['forwards']==24
    rows=roster['source']+(roster['target'] if stage=='full' else [])
    assert len(rows)==(24 if stage=='full' else 12) and all('night_rain_0' not in r['frame'] for r in rows)
    pre=g.memory_preflight()
    out.mkdir(mode=0o700)
    g.emit(out/'start.json',dict(preflight=pre,stage=stage,planned_forwards=len(rows),
       roster_sha256=g.digest(PLAN/'a6-roster.json'),thinning=('sha256(frame key and seed 2026); NumPy MT19937 sample without replacement' if stage=='thin' else None)))
    sources={}
    for n in (1,2):
        sources.update((seq,n) for seq in g.load(BULK/('shard-%02d'%n)/'frame-ids.json'))
    _,targets=g.audit()
    targetdrive='dusk_clear_0'
    tid=next(iter(targets[targetdrive]))
    n,receipt=targets[targetdrive][tid]
    g.torch.manual_seed(2026)
    g.torch.backends.cuda.matmul.allow_tf32=False
    g.torch.backends.cudnn.allow_tf32=False
    model=g.initialize(out,dict(drive=targetdrive,frame=tid,shard=n,input_receipt_sha256=receipt,roi_seed=2026),{})
    parity=g.feasibility.target.audit.parity
    frozen=parity.digest(model.state_dict())
    inv=g.load(PLAN/'a6-inventory.json')
    for name,info in inv['hooks'].items():
        assert sum(p.numel() for p in model.get_submodule(name).parameters())==info['parameters']
    sealed=g.load(INPUTS)['modes']
    datasets={}
    with torch.no_grad():
        for i,row in enumerate(rows,1):
            seq,num=row['frame'].rsplit('/',1)
            num=int(num)
            mode=row['mode']
            start=perf_counter()
            shard=sources[seq] if mode in ('SE','SER') else targets[seq][num][0]
            folder=BULK/('shard-%02d'%shard)
            flags=Interventions(True,not row['radar_retained'])
            cache=(shard,flags.suppress_radar)
            if cache not in datasets:
                ds=g.smoke.DSERTTrainingDataset(g.smoke.cfg.DATA_CONFIG,g.smoke.cfg.CLASS_NAMES,str(folder),training=False,
                      logger=g.smoke.common_utils.create_logger(rank=0))
                configure_dataset(ds,flags)
                assert ds.sweep_count==[0,0] and not ds.training
                datasets[cache]=(ds,{(r['sequence_name'],r['sample_idx']):j for j,r in enumerate(ds.infos)},
                                 g.load(folder/'complete.json')['files'])
            ds,indices,receipt=datasets[cache]
            index=indices[seq,num]
            paths=ds.infos[index]['sensor']
            for key in ('livox_path','rgb_left_path','thermal_left_path')+(('radar_path',) if row['radar_retained'] else ()):
                rel='processed_data/'+paths[key]
                assert g.digest(folder/rel)==receipt[rel]['sha256']
            lidar=folder/'processed_data'/paths['livox_path']
            points=np.load(str(lidar),allow_pickle=False)
            derived=None
            with ExitStack() as stack:
                if stage=='thin':
                    import hashlib
                    seed=int(hashlib.sha256(('2026:'+row['frame']).encode()).hexdigest()[:8],16)
                    select=np.sort(np.random.RandomState(seed).choice(len(points),len(points)//5,replace=False))
                    derived=out/('derived-%02d.npy'%i)
                    np.save(str(derived),points[select],allow_pickle=False)
                    from unittest.mock import patch
                    load=np.load
                    stack.enter_context(patch.object(np,'load',lambda path,*a,**kw:
                          load(str(derived) if str(path)==str(lidar) else path,*a,**kw)))
                b=ds.collate_batch([ds[index]])
            assert int(b['frame_id'][0])==num and set(b['images'])=={'camera_0','camera_1'}
            assert bool(len(b['points_radar']))==row['radar_retained']
            ref=sealed[mode][row['frame']]
            assert g.digest(Path(ref['path']))==row['sealed_prediction_sha256']
            with np.load(ref['path'],allow_pickle=False) as old:
                target=old['gt_boxes']
                use=(old['gt_names']=='Vehicle')&g.region_mask(target)
                assert use[row['gt_index']]
                gt=target[use]
                angles=old['gt_roll_pitch_yaw'][use]
                objects=list(zip(gt,Rotation.from_euler('xyz',angles).as_matrix()))
                xyz=np.stack([points[k] for k in ('x','y','z')],axis=1)
                if derived is not None:
                    xyz=xyz[select]
                density=[int((np.abs((xyz-origin[:3])@rot)<=origin[3:6]/2+1e-6).all(axis=1).sum()) for origin,rot in objects]
                if stage=='full':
                    assert density==old['gt_lidar_points'][use].tolist()
                calls={}
                def called(name):
                    def f(*_): calls[name]=calls.get(name,0)+1
                    return f
                reviews={}
                proposals={}
                def sparse(layer,cfg):
                    xy,z,c,grid=cfg
                    def f(_,__,x):
                        assert tuple(x.spatial_shape)==grid and x.features.shape[1]==c
                        reviews[layer]=observation(x.features,x.indices[:,1:],grid,xy,z,objects)
                    return f
                def vfe(_,__,b):
                    x=b['voxel_features']
                    indices=b['voxel_coords'][:,1:]
                    assert x.shape[1]==4 and indices.shape[1]==3
                    reviews['vfe']=observation(x,indices,(40,768,384),1,1,objects)
                def dense(layer,c):
                    def capture(x):
                        assert tuple(x.shape)==(1,c,96,48)
                        yy,xx=torch.meshgrid(torch.arange(96,device=x.device),torch.arange(48,device=x.device))
                        indices=torch.stack((yy.flatten(),xx.flatten()),1)
                        features=x[0].permute(1,2,0).reshape(-1,c)
                        reviews[layer]=observation(features,indices,(96,48),8,0,objects)
                    return capture
                def roi(_,__,batch):
                    proposals.update({k:batch[k].detach().cpu().numpy() for k in ('rois','roi_scores','roi_labels')})
                def radar_fusion(_,inputs,value):
                    reviews['radar_input_nonzero']=int(torch.count_nonzero(inputs[0][:,:512]))
                    dense('radar_fusion',512)(value)
                def gate(_,args,x):
                    calls['event_gate']=1
                    reviews['event_nonzero']=[int(torch.count_nonzero(args[0][:,2])),int(torch.count_nonzero(x[:,2]))]
                g.smoke.load_data_to_gpu(b)
                torch.cuda.synchronize()
                t=perf_counter()
                with ExitStack() as stack:
                    for layer,cfg in SPARSE.items():
                        hook(stack,getattr(model.lidar.backbone3d,layer),sparse(layer,cfg))
                    hook(stack,model.lidar.vfe,vfe)
                    hook(stack,model.lidar.map_to_bev,lambda _,__,b:dense('height',256)(b['spatial_features']))
                    hook(stack,model.lidar.backbone2d,lambda _,__,b:dense('bev',512)(b['spatial_features_2d']))
                    hook(stack,model.lidar.backbone2d_radar.fusion,radar_fusion)
                    hook(stack,model.lidar.dense_head,lambda _,a:dense('dense_input',512)(a[0]['spatial_features_2d']),True)
                    hook(stack,model.lidar.roi_head,roi)
                    hook(stack,model.lidar.roi_head.crossattention_head.cam_attn,gate)
                    hook(stack,model.camera.event_backbone,called('event'))
                    hook(stack,model.lidar.backbone3d_radar,called('radar'))
                    pred,_=g._forward_with_suppression(model,b,flags)
                torch.cuda.synchronize()
                seconds=perf_counter()-t
                assert calls.get('event',0)==0 and calls.get('radar',0)==int(row['radar_retained'])
                assert reviews.get('event_nonzero')==[0,0]
                if flags.suppress_radar:
                    assert reviews['radar_input_nonzero']==0
                values={**proposals,**{k:v.detach().cpu().numpy() for k,v in pred[0].items()}}
                check=compare(values,old) if stage=='full' else None
            inspected=g.inspect(gt,values)
            pi=g.overlap(gt,inspected['props'])
            di=inspected['ious']
            def localization(boxes,matrix):
                result=[]
                for j,box in enumerate(gt):
                    if not matrix.shape[1] or matrix[j].max()==0:
                        result.append(dict(iou=0.,errors=None))
                        continue
                    k=int(matrix[j].argmax())
                    delta=boxes[k]-box
                    result.append(dict(iou=float(matrix[j,k]),center=float(np.linalg.norm(delta[:3])),
                          dimensions=delta[3:6].tolist(),yaw=float((delta[6]+np.pi)%(2*np.pi)-np.pi)))
                return result
            g.emit(out/('frame-%02d.json'%i),dict(frame=row,gt=gt.tolist(),density=density,
                   real_points=len(xyz),real_input_sha256=g.digest(lidar),
                   retained_ordinal_sha256=hashlib.sha256(select.astype('<i8').tobytes()).hexdigest() if derived is not None else None,
                   captured=reviews,calls=calls,proposal=localization(inspected['props'],pi),
                   final=localization(inspected['pred'],di),matches=len(inspected['match']),
                   detections=len(inspected['pred']),confidence=inspected['scores'].tolist(),
                   parity=check,forward_seconds=seconds,elapsed_seconds=perf_counter()-start,
                   peak_allocated=torch.cuda.max_memory_allocated(),peak_reserved=torch.cuda.max_memory_reserved()))
            if check is not None and not all(x['passed'] for x in check.values()):
                raise RuntimeError('Strict sealed prediction parity failed at '+row['mode']+'/'+row['frame'])
    assert parity.digest(model.state_dict())==frozen
    g.emit(out/'complete.json',dict(status='PASS',forwards=len(rows),frozen_sha256=frozen))


if __name__=='__main__':
    main(sys.argv[1],Path(sys.argv[2]))
