"""Prepared benchmark. Default invocation prints the plan and runs no model."""
import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
from time import perf_counter

# The planning path does not load PyTorch or initialize CUDA.
PROFILES = (("dusk", (("dusk_clear_0",90),)),
            ("night", (("night_rain_0",0),("night_rain_1",0),("night_rain_2",326))))
REPO = Path(__file__).resolve().parents[1]


def bounded_batches(items, prepare, depth):
    if depth == 0:
        for item in items:
            yield item, prepare(item)
        return
    pending = deque()
    items = iter(items)
    with ThreadPoolExecutor(max_workers=1) as worker:
        for item in items:
            pending.append((item,worker.submit(prepare,item)))
            if len(pending) == depth:
                break
        while pending:
            item, future = pending.popleft()
            # Do not enqueue a replacement until the caller has consumed this batch.
            yield item, future.result()
            upcoming = next(items,None)
            if upcoming is not None:
                pending.append((upcoming,worker.submit(prepare,upcoming)))


def execute(args):
    import numpy as np
    import cmht_target_smoke as target
    from overlays.dsert import build
    from cmht_target_smoke import smoke, torch, audit

    source=Path(os.environ["DETECTOR_SOURCE"]).resolve()
    assert source in Path(smoke.al3d_det.__file__).resolve().parents
    assert smoke.subprocess.check_output(["git","-C",str(source),"rev-parse","HEAD"]).decode().strip()==smoke.REV
    os.chdir(str(source/"detection/tools"))
    smoke.cfg_from_yaml_file(smoke.CONFIG,smoke.cfg)
    for name in (smoke.CONFIG,smoke.cfg.DATA_CONFIG["_BASE_CONFIG_"]):
        assert Path(name).read_bytes()==smoke.subprocess.check_output(
            ["git","-C",str(source),"show","HEAD:detection/tools/"+name])
    smoke.cfg.ROOT_DIR=source/"detection"
    smoke.cfg.TAG=Path(smoke.CONFIG).stem
    smoke.cfg.EXP_GROUP_PATH="det_model_cfgs/dsert"
    torch.manual_seed(1024)
    np.random.seed(1024)
    private=(Path.home()/"dsert-build/private-cmht-geometry-20261206-v1").resolve()
    converted=private/"verified-products/converted"
    out=args.output.resolve()
    assert private in out.parents
    out.mkdir(mode=0o700)
    baseline=private/"target-smoke-v1"
    weights=Path.home()/"dsert-build/private-source-smoke-20261206-v1/checkpoint_epoch_20.pth"
    expected=json.loads((REPO/"runs/local-suppression-verification-20261206-v1/S5-audit.json").read_text())["state_before"]
    records=[]
    for profile, frames in PROFILES:
        profile_path=out/profile
        profile_path.mkdir()
        dataset,_,flags,_=target.inspect_batch(converted,*frames[0])
        initialized=perf_counter()
        with torch.no_grad():
            model=build(smoke.cfg.MODEL,len(smoke.cfg.CLASS_NAMES),dataset,flags)
            smoke.coverage(model,weights,profile_path)
            assert audit.parity.digest(model.state_dict())==expected
            model.cuda().eval()
            torch.cuda.synchronize()
            init=perf_counter()-initialized
            def prep(item):
                drive, frame, _=item
                started=perf_counter()
                with torch.no_grad():
                    _,batch,switches,_=target.inspect_batch(converted,drive,frame)
                return batch,switches,perf_counter()-started

            scheduled=[(drive,frame,i) for i in range(args.repeats) for drive,frame in frames]
            wall=perf_counter()
            for (drive,frame,repeat),(batch,switches,input_seconds) in bounded_batches(scheduled,prep,args.prefetch):
                assert switches==flags and batch["batch_size"]==1
                result=profile_path/("{}-{}-{}".format(drive,frame,repeat))
                result.mkdir()
                smoke.forward(model,batch,result)
                with np.load(str(baseline/drive/"private-outputs.npz"),allow_pickle=False) as a, \
                     np.load(str(result/"private-outputs.npz"),allow_pickle=False) as b:
                    assert set(a.files)==set(b.files)
                    for name in a.files:
                        if name.endswith("labels"):
                            np.testing.assert_array_equal(a[name],b[name])
                        else:
                            np.testing.assert_allclose(b[name],a[name],rtol=1e-5,atol=1e-6)
                row=json.loads((result/"forward.json").read_text())
                records.append(dict(drive=drive,frame=frame,repeat=repeat,input_seconds=input_seconds,
                                    audited_forward_seconds=row["elapsed_seconds"],
                                    peak_allocated_bytes=row["peak_allocated_bytes"],
                                    peak_reserved_bytes=row["peak_reserved_bytes"]))
            assert audit.parity.digest(model.state_dict())==expected
            records.append(dict(profile=profile,model_init_seconds=init,audited_end_to_end_seconds=perf_counter()-wall))
        del model
        torch.cuda.empty_cache()
    smoke.write_receipt(out/"benchmark.json",dict(prefetch_depth=args.prefetch,records=records))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--prefetch",choices=(0,1,2),type=int,default=0)
    parser.add_argument("--repeats",type=int,default=1)
    parser.add_argument("--output",type=Path)
    parser.add_argument("--execute",action="store_true")
    args=parser.parse_args()
    if args.execute:
        if args.output is None or args.repeats<1:
            parser.error("--execute requires a unique private output and positive repeat count")
        execute(args)
    else:
        print(json.dumps(dict(profiles=PROFILES,prefetch_depth=args.prefetch,repeats=args.repeats,
                              detector_executed=False)))
