"""Production M4. Reuses the verified batch-one FP32 update."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import random
import subprocess
import sys
from time import perf_counter

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[1]
PREP=REPO/'runs/local-m4-preparation-20261206-v1'
sys.path[:0]=[str(PREP),str(REPO)]
from feasibility import (audit,schedule,digest,load,INPUT,CONTRACT_SHA,recipe,smoke,target,torch,
                         np,build,configure,prepare_batch,update,frozen)
from checkpointing import save_chunk,restore_chunk


def write(path,obj):
    with path.open('x') as file:
        json.dump(obj,file,sort_keys=True,indent=2)
        file.write('\n')


def initialize(method,held,selected,out,coverage_dir):
    source=Path(os.environ['DETECTOR_SOURCE']).resolve()
    assert subprocess.check_output(['git','-C',str(source),'rev-parse','HEAD']).decode().strip()==smoke.REV
    os.chdir(str(source/'detection/tools'))
    smoke.cfg_from_yaml_file(smoke.CONFIG,smoke.cfg)
    paths=[smoke.CONFIG,smoke.cfg.DATA_CONFIG['_BASE_CONFIG_']]
    for name in paths:
        assert Path(name).read_bytes()==subprocess.check_output(
            ['git','-C',str(source),'show','HEAD:detection/tools/'+name])
    smoke.cfg.ROOT_DIR=source/'detection'
    smoke.cfg.TAG=Path(smoke.CONFIG).stem
    smoke.cfg.EXP_GROUP_PATH='det_model_cfgs/dsert'
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    random.seed(recipe.SEED)
    np.random.seed(recipe.SEED)
    torch.manual_seed(recipe.SEED)
    datasets={}
    ds,_,flags=prepare_batch(datasets,selected[0],held)
    model=build(smoke.cfg.MODEL,len(smoke.cfg.CLASS_NAMES),ds,flags)
    weights=Path.home()/'dsert-build/private-source-smoke-20261206-v1/checkpoint_epoch_20.pth'
    smoke.coverage(model,weights,coverage_dir)
    receipt=load(coverage_dir/'checkpoint-coverage.json')
    assert receipt['matched']==receipt['expected']==1320 and receipt['parameter_count']==121712405
    model.cuda().eval()
    before={name:model.get_submodule(name).weight.detach().clone() for name in recipe.PATHS}
    params=recipe.prepare_parameters(model,method)
    assert all(torch.equal(v,model.get_submodule(name).weight) for name,v in before.items())
    assert not torch.is_autocast_enabled() and all(p.dtype==torch.float32 for p in model.parameters())
    expected=73728 if method=='A3' else 3072
    assert sum(p.numel() for p in params)==expected
    configure(model)
    optimizer=torch.optim.AdamW(params,lr=recipe.LR,weight_decay=0)
    return model,optimizer,datasets,dict(method=method,holdout=held,schedule=selected,
        contract=CONTRACT_SHA,checkpoint_sha256=smoke.CKPT,upstream=smoke.REV,
        config_sha256=digest(Path(paths[0])),base_config_sha256=digest(Path(paths[1])),
        frozen_digest=frozen(model),torch=torch.__version__,gpu=torch.cuda.get_device_name(0),
        selected_parameters=expected,resolved_configuration=json.loads(json.dumps(smoke.cfg,default=str)),
        code_sha256={p.name:digest(p) for p in [Path(__file__),PREP/'feasibility.py',PREP/'checkpointing.py',
              PREP/'folds.py',REPO/'overlays/dsert_adaptation.py',REPO/'overlays/dsert.py',
              REPO/'overlays/event_fusion.py',Path(recipe.__file__)]})


def transfer_verification(path,identity,status):
    helper=HERE/'verify_chunk.py'
    subprocess.check_call([sys.executable,str(helper),str(path),str(identity),str(status)],
                          env=dict(os.environ,CUDA_VISIBLE_DEVICES=''))


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--held',required=True,choices=recipe.DRIVES)
    p.add_argument('--method',required=True,choices=('A3','A4'))
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--restore-final',action='store_true')
    p.add_argument('--resume',action='store_true')
    args=p.parse_args()
    assert load(HERE/'approval.json')['scope']=='eight_production_fits'
    assert not (args.resume and args.restore_final)
    out=args.output.resolve()
    assert Path.home()/'dsert-build' in out.parents and REPO not in out.parents
    mode=args.method
    held=args.held
    folds,grouped=audit()
    selected=schedule(folds,grouped,held)
    assert len(selected)==1024 and all(e['drive']!=held for e in selected)
    if args.restore_final or args.resume:
        coverage=out/('fresh-restore' if args.restore_final else 'resume-{}'.format(os.getpid()))
        coverage.mkdir(mode=0o700)
    else:
        out.mkdir(mode=0o700)
        coverage=out
    start=perf_counter()
    model,optimizer,datasets,identity=initialize(mode,held,selected,out,coverage)
    path=out/'identity.json'
    if args.restore_final or args.resume:
        assert identity==load(path)
    else:
        write(path,identity)
    if args.restore_final:
        restorations=[]
        for step in (64,128,192,256):
            checkpoint=out/('update-%04d.pt'%step)
            assert load(out/('verified-%04d.json'%step))['sha256']==digest(checkpoint)
            assert restore_chunk(checkpoint,model,optimizer,identity)==step
            assert frozen(model)==identity['frozen_digest']
            assert all(float(o['step'])==step for o in optimizer.state.values())
            restorations.append(dict(update=step,sha256=digest(checkpoint)))
        receipts=[]
        for step in (64,128,192,256):
            receipts.append(dict(chunk=step,digest=digest(out/('updates-%04d.jsonl'%step))))
        write(coverage/'complete.json',dict(status='PASS',restorations=restorations,loss_receipts=receipts,
                                    optimizer_updates=256,exposures=1024,seconds=perf_counter()-start,
                                    frozen_digest=identity['frozen_digest']))
        return

    completed=0
    if args.resume:
        finished=[i for i in (64,128,192,256) if (out/('verified-%04d.json'%i)).is_file()]
        assert finished==list(range(64,64*(len(finished)+1),64))
        if finished:
            completed=finished[-1]
            checkpoint=out/('update-%04d.pt'%completed)
            assert load(out/('verified-%04d.json'%completed))['sha256']==digest(checkpoint)
            assert restore_chunk(checkpoint,model,optimizer,identity)==completed
    for boundary in range(completed+64,257,64):
        began=perf_counter()
        journal=out/('updates-%04d.in-progress-%d.jsonl'%(boundary,os.getpid()))
        torch.cuda.reset_peak_memory_stats()
        with journal.open('x') as stream:
            for i in range(boundary-64,boundary):
                row=update(model,optimizer,selected[4*i:4*i+4],datasets,held)
                assert all(float(o['step'])==i+1 for o in optimizer.state.values())
                row['update']=i+1
                row['elapsed_seconds']=perf_counter()-began
                stream.write(json.dumps(row,sort_keys=True)+'\n')
                stream.flush()
        assert frozen(model)==identity['frozen_digest']
        metrics=out/('updates-%04d.jsonl'%boundary)
        os.link(str(journal),str(metrics))
        summary=dict(method=mode,holdout=held,update=boundary,exposures=4*boundary,
                     chunk_seconds=perf_counter()-began,fit_elapsed_seconds=perf_counter()-start,
                     peak_allocated=torch.cuda.max_memory_allocated(),peak_reserved=torch.cuda.max_memory_reserved(),
                     loss_receipt_sha256=digest(metrics))
        # Persist exact chunk metrics and their hash alongside the checkpoint.
        # Stable identity for recovery is independent of the chunk-specific measurements.
        checkpoint=out/('update-%04d.pt'%boundary)
        checkpoint_sha=save_chunk(checkpoint,model,optimizer,boundary,identity,measurements=summary)
        verified=out/('verified-%04d.json'%boundary)
        transfer_verification(checkpoint,path,verified)
        assert load(verified)['sha256']==checkpoint_sha
        print(json.dumps(dict(event='checkpoint_verified',sha256=checkpoint_sha,**summary)),flush=True)
        if int(os.environ.get('M4_FIRST_FIT','0')) and boundary==64:
            estimate=(summary['chunk_seconds']*32 + 8*65)*1.2
            print(json.dumps(dict(event='budget_projection',seconds=estimate,ceiling=9120)),flush=True)
            if estimate>9120:
                raise RuntimeError('Measured first-chunk projection exceeds authorized ceiling')
    write(out/'training-complete.json',dict(updates=256,exposures=1024,seconds=perf_counter()-start,
                       frozen_digest=identity['frozen_digest']))


if __name__=='__main__':
    main()
