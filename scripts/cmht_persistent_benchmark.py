"""Persistent FP32 benchmark. With no --execute, emit only the plan."""
import argparse
import builtins
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter, process_time
from types import MethodType
from unittest.mock import patch

FRAMES = (("dusk_clear_0",90),("night_rain_0",0),("night_rain_1",0),("night_rain_2",326))
REPO = Path(__file__).resolve().parents[1]


def stamp():
    return datetime.now().astimezone().isoformat(timespec="microseconds")


def bounded_batches(items, prepare, depth):
    if depth == 0:
        for item in items:
            yield item, prepare(item), 0.
        return
    pending = deque()
    items = iter(items)
    with ThreadPoolExecutor(max_workers=1) as worker:
        def submit():
            item = next(items, None)
            if item is not None:
                pending.append((item,worker.submit(prepare,item)))
        for _ in range(depth):
            submit()
        while pending:
            item, future = pending.popleft()
            started = perf_counter()
            value = future.result()
            waiting = perf_counter() - started
            submit()
            yield item, value, waiting


def execute(args):
    import cv2
    import numpy as np
    import cmht_target_smoke as target
    from overlays.dsert import Interventions, build, _forward_with_suppression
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
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    private=(Path.home()/"dsert-build/private-cmht-geometry-20261206-v1").resolve()
    converted=private/"verified-products/converted"
    out=args.output.resolve()
    assert private in out.parents
    out.mkdir(mode=0o700)
    baseline=private/"target-smoke-v1"
    weights=Path.home()/"dsert-build/private-source-smoke-20261206-v1/checkpoint_epoch_20.pth"
    expected=json.loads((REPO/"runs/local-suppression-verification-20261206-v1/S5-audit.json").read_text())["state_before"]
    references={}
    source_inputs={}
    for drive,_ in FRAMES:
        with np.load(str(baseline/drive/"private-outputs.npz"),allow_pickle=False) as prior:
            references[drive]={key:prior[key] for key in prior.files}
        source_inputs[drive]=json.loads((baseline/drive/"verified-target-forward.json").read_text())

    def prepare(item):
        drive,frame,_=item
        started=perf_counter()
        accesses=[]
        with torch.no_grad(), patch.object(builtins,"open",audit.record_open(builtins.open,"open",accesses,converted)), \
             patch.object(np,"load",audit.record_open(np.load,"numpy.load",accesses,converted)), \
             patch.object(cv2,"imread",audit.record_open(cv2.imread,"cv2.imread",accesses,converted)):
            dataset,batch,flags,receipt=target.inspect_batch(converted,drive,frame)
        assert flags==Interventions(True,drive!="dusk_clear_0")
        reference=source_inputs[drive]
        for key in ("original_frame","drive","flags","tensors","hashes","raw_annotation_sha256"):
            assert receipt[key]==reference[key],key
        paths=[row["path"] for row in accesses]
        assert not any("/VOXEL_L/" in p or "/rectified_EVENT_L/" in p for p in paths)
        assert any("/RADAR_Tilted/" in p for p in paths)==(not flags.suppress_radar)
        assert bool(len(batch["points_radar"]))==(not flags.suppress_radar)
        assert batch["batch_size"]==1
        return dataset,batch,flags,receipt,perf_counter()-started

    # Use the first actual batch to construct the model, without an extra forward.
    scheduled=[(drive,frame,repeat) for repeat in range(args.repeats) for drive,frame in FRAMES]
    entry=perf_counter()
    first=prepare(scheduled[0])
    initialized=perf_counter()
    with torch.no_grad():
        model=build(smoke.cfg.MODEL,len(smoke.cfg.CLASS_NAMES),first[0],Interventions(True,False))
        smoke.coverage(model,weights,out)
        assert audit.parity.digest(model.state_dict())==expected
        model.cuda().eval()
        assert all(p.dtype==torch.float32 for p in model.parameters())
        torch.cuda.synchronize()
        init=perf_counter()-initialized

        # The arguments are per-call values. No module or dataset mode is mutated
        # between dusk and night, and the original event-disabled fusion stays bound.
        model.forward=MethodType(_forward_with_suppression,model)
        calls=Counter()
        props={}
        gate=[]
        radar_dense=[]
        radar_sparse={}
        camera_visits=[]
        attention_visits=[]
        current=[None]
        def count(name):
            def hook(*_):
                calls[name]+=1
            return hook
        def roi(_,inputs,output):
            props.update({key:output[key].detach() for key in ("rois","roi_scores","roi_labels")})
        hooks=[]
        for name in ("img_backbone","thermal_backbone","event_backbone"):
            hooks.append(getattr(model.camera,name).register_forward_pre_hook(count(name)))
        for name in ("vfe_radar","backbone3d_radar","map_to_bev_radar","backbone2d_radar"):
            hooks.append(getattr(model.lidar,name).register_forward_pre_hook(count(name)))
        hooks.append(model.lidar.roi_head.register_forward_hook(roi))
        fusion=model.lidar.roi_head.crossattention_head
        assert list(fusion.image_list)==["camera_0","camera_1","camera_2"]
        saved_project=fusion.point_projector.forward
        def projected(*a,**kw):
            current[0]=kw["cam_key"]
            camera_visits.append(current[0])
            return saved_project(*a,**kw)
        fusion.point_projector.forward=projected
        hooks.append(fusion.fuse_blocks.register_forward_pre_hook(lambda *_:attention_visits.append(current[0])))
        hooks.append(fusion.cam_attn.register_forward_hook(lambda _,a,b:gate.extend([a[0][:,2],b[:,2]])))
        hooks.append(model.lidar.backbone2d_radar.fusion.register_forward_pre_hook(
            lambda _,a:radar_dense.append(a[0][:,:model.lidar.backbone2d_radar.num_bev_features])))
        for i,projection in enumerate(model.lidar.lidar_radar_union.projector_list):
            def capture(index):
                def hook(_,a):
                    radar_sparse[index]=a[0][:,a[0].shape[1]//2:]
                return hook
            hooks.append(projection.register_forward_pre_hook(capture(i)))

        def prepared(item):
            return first if item==scheduled[0] else prepare(item)

        records=[]
        loop_start=perf_counter()
        loop_cpu=process_time()
        warm_end=None
        steady_start=None
        steady_cpu=None
        try:
            with (out/"frames.jsonl").open("x") as journal:
                for (drive,frame,repeat), (_,batch,flags,receipt,input_seconds), waiting in bounded_batches(
                        scheduled,prepared,args.prefetch):
                    calls.clear()
                    props.clear()
                    gate.clear()
                    radar_dense.clear()
                    radar_sparse.clear()
                    camera_visits.clear()
                    attention_visits.clear()
                    current[0]=None
                    torch.cuda.reset_peak_memory_stats()
                    began=perf_counter()
                    began_stamp=stamp()
                    smoke.load_data_to_gpu(batch)
                    torch.cuda.synchronize()
                    transferred=perf_counter()
                    predictions,_=model(batch,flags)
                    torch.cuda.synchronize()
                    forwarded=perf_counter()
                    ended_stamp=stamp()
                    assert len(predictions)==1
                    assert calls["img_backbone"]==calls["thermal_backbone"]==1 and not calls["event_backbone"]
                    assert "camera_2" not in camera_visits+attention_visits
                    assert camera_visits==["camera_0","camera_1"]
                    for name in ("vfe_radar","backbone3d_radar","map_to_bev_radar","backbone2d_radar"):
                        assert calls[name]==int(not flags.suppress_radar),name
                    assert len(gate)==2 and len(radar_dense)==1 and len(radar_sparse)==5
                    for value in gate+(radar_dense+list(radar_sparse.values()) if flags.suppress_radar else []):
                        assert not torch.count_nonzero(value).item()
                    arrays={key:value.detach().cpu().numpy() for key,value in
                            dict(props,**{k:predictions[0][k] for k in ("pred_boxes","pred_scores","pred_labels")}).items()}
                    prior=references[drive]
                    assert arrays.keys()==prior.keys()
                    comparisons={}
                    for key,value in arrays.items():
                        ref=prior[key]
                        assert value.shape==ref.shape and value.dtype==ref.dtype,key
                        assert np.isfinite(value).all(),key
                        if key.endswith("labels"):
                            np.testing.assert_array_equal(value,ref,err_msg=key)
                        else:
                            np.testing.assert_allclose(value,ref,rtol=1e-5,atol=1e-6,err_msg=key)
                        comparisons[key]=dict(shape=list(value.shape),exact=bool(np.array_equal(value,ref)),
                                              max_abs=float(np.max(np.abs(value-ref))) if value.size else 0.)
                    file=out/("{}-{}-{}.npz".format(drive,frame,repeat))
                    np.savez_compressed(str(file),**arrays)
                    artifact_sha=hashlib.sha256(file.read_bytes()).hexdigest()
                    done=perf_counter()
                    row=dict(drive=drive,frame=frame,repeat=repeat,flags=vars(flags),input_hashes=receipt["hashes"],
                             input_seconds=input_seconds,queue_wait_seconds=waiting,transfer_seconds=transferred-began,
                             forward_seconds=forwarded-transferred,validate_and_write_seconds=done-forwarded,
                             consumer_seconds=done-began,gpu_start=began_stamp,gpu_end=ended_stamp,
                             peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                             peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                             output_sha256=artifact_sha,equivalence=comparisons)
                    records.append(row)
                    journal.write(json.dumps(row)+"\n")
                    journal.flush()
                    print("PASS {} {} pass {}".format(drive,frame,repeat+1),flush=True)
                    if repeat==0 and drive==FRAMES[-1][0]:
                        warm_end=done
                        steady_start=stamp()
                        steady_cpu=process_time()
        finally:
            for hook in hooks:
                hook.remove()
            fusion.point_projector.forward=saved_project
        finish=perf_counter()
        steady_end=stamp()
        steady_cpu_time=process_time()-steady_cpu
        loop_cpu_time=process_time()-loop_cpu
        assert audit.parity.digest(model.state_dict())==expected
        assert len(records)==len(scheduled)
    smoke.write_receipt(out/"benchmark.json",dict(prefetch_depth=args.prefetch,records=records,state_digest=expected,
                         model_init_seconds=init,first_input_seconds=first[-1],wall_seconds=perf_counter()-entry,
                         loop_seconds=finish-loop_start,loop_cpu_seconds=loop_cpu_time,
                         steady_seconds=finish-warm_end,steady_cpu_seconds=steady_cpu_time,
                         steady_start=steady_start,steady_end=steady_end))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--prefetch",choices=(0,2),type=int,default=0)
    parser.add_argument("--repeats",type=int,default=4)
    parser.add_argument("--output",type=Path)
    parser.add_argument("--execute",action="store_true")
    args=parser.parse_args()
    if args.execute:
        if args.output is None or args.repeats!=4:
            parser.error("Approved run requires four passes and a unique private output")
        execute(args)
    else:
        print(json.dumps(dict(frames=FRAMES,prefetch_depth=args.prefetch,repeats=args.repeats,detector_executed=False)))
