"""Prepared held-out adapted evaluator input runner. Default is roster-only."""
import argparse
import fcntl
import os
from pathlib import Path
import subprocess
import sys

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[1]
sys.path.insert(0,str(REPO/'runs/local-m4-preparation-20261206-v1'))
from folds import audit,digest,load,INPUT

parser=argparse.ArgumentParser()
parser.add_argument('--method',choices=('A3','A4'),required=True)
parser.add_argument('--drive',required=True)
parser.add_argument('--execute',action='store_true')
parser.add_argument('--approval',type=Path)
parser.add_argument('--output',type=Path)
parser.add_argument('--prefetch',type=int,choices=(0,2),default=2)
args=parser.parse_args()
folds,groups=audit()
assert args.drive in groups
keys=groups[args.drive]
if not args.execute:
    print(dict(method=args.method,heldout=args.drive,frames=len(keys),prefetch=args.prefetch,shards=sorted({s for s,_ in keys.values()})))
    sys.exit(0)
if args.approval is None or load(args.approval).get('scope')!='adapted_heldout_inference':
    parser.error('Separate adapted inference approval required')
if args.output is None:
    parser.error('Private output required')

from train import smoke, torch, np, recipe, frozen, build, target, CONTRACT_SHA
from cmht_persistent_benchmark import bounded_batches
from overlays.dsert import Interventions, configure_dataset
sys.path.insert(0,str(REPO/'runs/local-bulk-acquisition-20261206-v1'))
from bulk_io import verify_complete, put_json, verify_file

source=Path(os.environ['DETECTOR_SOURCE'])
assert subprocess.check_output(['git','-C',str(source),'rev-parse','HEAD']).decode().strip()==smoke.REV
os.chdir(str(source/'detection/tools'))
smoke.cfg_from_yaml_file(smoke.CONFIG,smoke.cfg)
smoke.cfg.ROOT_DIR=source/'detection'
smoke.cfg.TAG=Path(smoke.CONFIG).stem
smoke.cfg.EXP_GROUP_PATH='det_model_cfgs/dsert'
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=False
torch.manual_seed(1024)
np.random.seed(1024)
output=args.output.resolve()
build_root=Path.home()/'dsert-build'
assert build_root in output.parents and 'private-M4-heldout' in output.parts[-2]
fit=build_root/'private-M4-production-20261206-v1'/('{}-{}'.format(args.method,args.drive))
identity=load(fit/'identity.json')
assert identity['contract']==CONTRACT_SHA and identity['holdout']==args.drive and identity['method']==args.method
assert identity['checkpoint_sha256']==smoke.CKPT
assert identity['config_sha256']==digest(Path(smoke.CONFIG))
assert identity['base_config_sha256']==digest(Path(smoke.cfg.DATA_CONFIG['_BASE_CONFIG_']))
chunk=fit/'update-0256.pt'
sha=digest(chunk)
restorations=load(fit/'fresh-restore/complete.json')['restorations']
assert dict(update=256,sha256=sha) in restorations
saved=torch.load(str(chunk),map_location='cpu')
assert saved['identity']==identity and saved['update']==256
output.mkdir(mode=0o700,parents=True,exist_ok=True)
lock=(output/'run.lock').open('a')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
flags=Interventions(True,args.drive!='dusk_clear_0')
model=None
done=0
for shard in sorted({s for s,_ in keys.values()}):
    root=INPUT/('shard-%02d'%shard)
    ids=sorted(k for k,(s,_) in keys.items() if s==shard)
    receipt_hash=keys[ids[0]][1]
    assert digest(root/'complete.json')==receipt_hash
    sealed=load(root/'complete.json')
    out=output/root.name
    if (out/'complete.json').exists():
        receipt=verify_complete(out,sealed['plan_sha256'])
        assert receipt['checkpoint_sha256']==sha and receipt['original_ids']==ids
        done+=len(ids)
        continue
    out.mkdir(mode=0o700,exist_ok=True)
    p=out/'frames.json'
    journal=load(p) if p.exists() else {}
    assert set(map(int,journal))<=set(ids)
    for entry in journal.values():
        verify_file(out/entry['artifact'],entry)
    ds=smoke.DSERTTrainingDataset(smoke.cfg.DATA_CONFIG,smoke.cfg.CLASS_NAMES,str(root),training=False,
                   logger=smoke.common_utils.create_logger(rank=0))
    configure_dataset(ds,flags)
    lookup={item['sample_idx']:i for i,item in enumerate(ds.infos)}
    assert sorted(lookup)==ids and ds.sweep_count==[0,0]
    if model is None:
        model=build(smoke.cfg.MODEL,len(smoke.cfg.CLASS_NAMES),ds,flags)
        coverage=output/('coverage-%d'%os.getpid())
        coverage.mkdir()
        smoke.coverage(model,build_root/'private-source-smoke-20261206-v1/checkpoint_epoch_20.pth',coverage)
        model.cuda().eval()
        recipe.prepare_parameters(model,args.method)
        assert frozen(model)==identity['frozen_digest']
        with torch.no_grad():
            params={n:t for n,t in model.named_parameters() if t.requires_grad}
            assert params.keys()==saved['parameters'].keys()
            for n,t in params.items():
                t.copy_(saved['parameters'][n])
        model_state=target.audit.parity.digest(model.state_dict())
        props={}
        def collect(_,__,batch):
            props.update({k:batch[k].detach() for k in ('rois','roi_scores','roi_labels')})
        model.lidar.roi_head.register_forward_hook(collect)
    def prepare(frame):
        return ds.collate_batch([ds[lookup[frame]]])
    pending=[i for i in ids if str(i) not in journal]
    with torch.no_grad():
        for frame,batch,_ in bounded_batches(pending,prepare,args.prefetch):
            info=ds.infos[lookup[frame]]
            assert batch['batch_size']==1 and int(batch['frame_id'][0])==frame
            assert set(batch['images'])=={'camera_0','camera_1'}
            if flags.suppress_radar:
                assert batch['points_radar'].shape==(0,5)
            smoke.load_data_to_gpu(batch)
            props.clear()
            result,_=model(batch)
            raw={k:result[0][k] for k in ('pred_boxes','pred_scores','pred_labels')}
            raw.update(props)
            arrays={k:v.detach().cpu().numpy() for k,v in raw.items()}
            assert all(np.isfinite(a).all() for a in arrays.values())
            ann=info['annos']
            arrays.update(gt_boxes=np.asarray(ann['gt_boxes_livox'])[:,:7],gt_names=ann['name'])
            name='%08d.npz'%frame
            temp=out/('%08d.partial-%d.npz'%(frame,os.getpid()))
            np.savez_compressed(str(temp),**arrays)
            os.link(str(temp),str(out/name))
            temp.unlink()
            journal[str(frame)]=dict(artifact=name,size=(out/name).stat().st_size,sha256=digest(out/name),
                                      drive=args.drive,original_id=frame,suppression=vars(flags),
                                      input_receipt_sha256=receipt_hash,adaptation_checkpoint_sha256=sha)
            put_json(p,journal,True)
    assert target.audit.parity.digest(model.state_dict())==model_state
    files={v['artifact']:v for v in journal.values()}
    files['frames.json']=dict(size=p.stat().st_size,sha256=digest(p))
    put_json(out/'complete.json',dict(files=files,original_ids=ids,checkpoint_sha256=sha,
                                      plan_sha256=sealed['plan_sha256']))
    (out/'complete.json').chmod(0o400)
    verify_complete(out,sealed['plan_sha256'])
    done+=len(ids)
assert done==len(keys)
print(dict(heldout=args.drive,method=args.method,predictions=done))
