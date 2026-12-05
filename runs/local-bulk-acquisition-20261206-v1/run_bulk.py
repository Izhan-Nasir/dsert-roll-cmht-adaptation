"""Execute sealed local shards, with no detector entry point."""
from concurrent.futures import ThreadPoolExecutor
import fcntl
import importlib.util
import os
from pathlib import Path
import pickle
import re
import subprocess
import sys
from time import monotonic
from urllib.parse import quote
import zlib

import cv2
import numpy as np
import pickle5

from bulk_io import (Budget, atomic, digest, file_hash, load, manifest, member_path,
                     put_json, read_http, require, storage_check, unpack, verify_complete, verify_file)

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO/'scripts'))
from convert_cmht_geometry import CLASSES, box_arrays, convert_cloud, camera_payload, geometry_fixture
from kaggle_cmht_audit import read_cloud, cuboids, project, ARCHIVES
from kaggle_intake_probe import MAC, SHARE

HOME = Path.home()/'dsert-build'
PRIOR = HOME/'private-source-annotation-contract-20261206-v1'
SMOKE = HOME/'private-source-smoke-20261206-v1'
GEOM = HOME/'private-cmht-geometry-20261206-v1'
LABELS = HOME/'private-cmht-label-audit-v1'
ROOT = HOME/'private-bulk-acquisition-20261206-v1'
SOURCE = HOME/'detector-v2-source'
RECEIPTS = REPO/'runs/local-source-annotation-contract-20261206-v1'
RUN = Path(__file__).resolve().parent
REV = 'a8e1162b1cc5c95e50ff2020d206af965758ddef'
HF = 'https://huggingface.co'
DATASET = '/datasets/jeongyh98/DSERT-RoLL'
CONTRACT = '8b2d0cddeb5e07bda8ba25588820f89d2c4dc638354e699dddd799248a7fa488'
CAP = 8_000_000_000
PERSISTENT = 58_284_000_000


def log(**message):
    import json
    print(json.dumps(message, sort_keys=True), flush=True)


def collect_files(root):
    return {str(p.relative_to(root)): dict(size=p.stat().st_size,sha256=file_hash(p))
            for p in root.rglob('*') if p.is_file()}


def unique_storage(root):
    seen = set()
    logical = allocated = 0
    for entry in root.rglob('*'):
        stat = entry.stat()
        if (stat.st_dev,stat.st_ino) not in seen:
            seen.add((stat.st_dev,stat.st_ino))
            logical += stat.st_size
            allocated += stat.st_blocks*512
    return logical, allocated


def linked(path, original):
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():
        require(os.path.samefile(str(path),str(original)), 'Reused file no longer links verified original')
    else:
        os.link(str(original),str(path))


def saved(path, data):
    if path.exists():
        verify_file(path,dict(size=len(data),sha256=digest(data)))
    else:
        atomic(path, data)


def existing(path, size, sha):
    if path.exists():
        verify_file(path,dict(size=size,sha256=sha))
        return True
    return False


def source_rows(root, spec, budget, monitor):
    original = manifest(SMOKE/'pilot_manifest.json',
                        'b7098079146c92ee6b8001dd1e161fc3ae31975c73cfedaf3e2a250b2b84a674')
    pinned = {window['sequence']:window for window in original['windows']}
    grid = SOURCE/'detection/tools/preprocess_event_voxel.py'
    blob = subprocess.check_output(['git','-C',str(SOURCE),'hash-object',str(grid)]).decode().strip()
    require(blob == '5d4b29b4c687575bfa2a992ac4223888fca8b402','Event preprocessor differs')
    loader = importlib.util.spec_from_file_location('event_converter',str(grid))
    converter = importlib.util.module_from_spec(loader)
    loader.loader.exec_module(converter)
    import json
    historic = load(REPO/'runs/source-smoke-input/summary.json')
    expected = {m['path']:m['sha256'] for m in historic['members']}
    expected.update({m['path']:m['sha256'] for m in
                     map(json.loads,(RECEIPTS/'acquisition.jsonl').read_text().splitlines())
                     if m.get('status')=='PASS'})
    processed = root/'processed_data'
    stage = root/'metadata'
    frames = {}
    grid_bytes = 0
    grid_count = 0
    raw_bytes = 0
    for row in spec['rows']:
        seq = row['identity']
        plan = pinned[seq]
        require(row['frame_ids']==plan['ids'] and [(m['name'],m['size']) for m in row['members']]
                ==[tuple(m) for m in plan['files']], 'Source plan membership mismatch')
        frames[seq] = row['frame_ids']
        remote = [m for m in row['members'] if not m['reuse']]
        metadata = {}
        if remote:
            path = stage/member_path(seq+'.json')
            if not path.exists():
                raw = read_http(budget, HF+'/api'+DATASET+'/paths-info/'+REV, 600000,
                                metadata=True,post={'paths':[m['name'] for m in remote],'expand':False})
                atomic(path,raw)
            meta = load(path)
            metadata = {x['path']:x for x in meta}
            require(set(metadata)=={m['name'] for m in remote}, 'Release metadata coverage mismatch')

        def fetch(member):
            name,size,reuse = (member[k] for k in ('name','size','reuse'))
            path = processed/member_path(name)
            if reuse:
                origin = Path(reuse)
                verify_file(origin,dict(size=size,sha256=expected[name]))
                linked(path,origin)
                return
            release = metadata[name]
            lfs = release.get('lfs') or {}
            sha = lfs.get('oid') or lfs.get('sha256')
            git = release.get('oid')
            require(release['size']==size and (sha or git), 'Missing pinned source size or digest')
            if sha and existing(path,size,sha):
                return
            if path.exists() and not sha:
                data = path.read_bytes()
            else:
                data = read_http(budget,HF+DATASET+'/resolve/'+REV+'/'+quote(name),size)
            if sha:
                require(digest(data)==sha,'Pinned LFS SHA-256 mismatch')
            else:
                import hashlib
                require(len(data)==size and hashlib.sha1(b'blob '+str(size).encode()+b'\x00'+data).hexdigest()==git,
                        'Pinned Git object mismatch')
            saved(path,data)

        with ThreadPoolExecutor(max_workers=2) as pool:
            for _ in pool.map(fetch,row['members']):
                pass
        raw_bytes += sum(m['size'] for m in row['members'])
        with (processed/member_path(seq+'/label.pkl')).open('rb') as stream:
            labels = pickle5.load(stream)
        original_ids = {row['sample_idx'] for row in labels['info']}
        require(set(plan['ids']) <= original_ids and 'calibration' in labels['meta'], 'Original label identity mismatch')
        for frame in plan['ids']:
            stem = '{:04d}.npz'.format(frame)
            event = processed/member_path(seq+'/rectified_EVENT_L/'+stem)
            output = processed/member_path(seq+'/VOXEL_L/'+stem)
            prior = SMOKE/'sample/processed_data'/member_path(seq+'/VOXEL_L/'+stem)
            if prior.is_file():
                sample = load(REPO/'runs/local-source-smoke-input-20261206-v1/event-grid.json')
                linked(output,prior)
            else:
                sample = None
                if not output.exists():
                    temporary = output.with_name(stem+'.partial.npz')
                    converter._convert_one_npz(event,temporary,5,1152,704,True)
                    os.link(str(temporary),str(output))
                    temporary.unlink()
            with np.load(str(output),allow_pickle=False) as container:
                voxel = container['voxel']
                require(voxel.shape==(5,704,1152) and voxel.dtype==np.float32 and np.isfinite(voxel).all(),
                        'Invalid event grid')
                if sample:
                    require(digest(voxel.tobytes())==sample['grid_sha256'], 'Reused event grid digest mismatch')
            require(output.stat().st_size <= 16_225_000,'Event grid exceeds per-frame bound')
            grid_count += 1
            grid_bytes += output.stat().st_size
        monitor()
        log(event='source_sequence_verified',sequence=seq,frames=len(plan['ids']),network_bytes=budget.total)
    saved(root/'ImageSets/final/val.txt',('\n'.join(frames)+'\n').encode())
    put_json(root/'frame-ids.json',frames,True)
    return dict(frames=sum(map(len,frames.values())),raw_bytes=raw_bytes,converted_bytes=0,
                grid_bytes=grid_bytes,grid_count=grid_count)


def check_crc(path, size, crc):
    require(path.is_file() and path.stat().st_size==size and zlib.crc32(path.read_bytes())==crc,
            'ZIP CRC/size mismatch: '+path.name)


def missing_segments(entries, exists):
    contiguous = []
    for member in entries:
        if exists(member):
            if contiguous:
                yield contiguous
                contiguous = []
        else:
            contiguous.append(member)
    if contiguous:
        yield contiguous


def target_rows(root, spec, budget, monitor):
    drive = spec['drive']
    identity = GEOM/drive
    indexes = HOME/'private-cmht-index-20261206-v1'
    index = load(indexes/(drive+'.json'))
    archive,total = ARCHIVES[drive]
    require(archive == spec['archive'] == index['archive'] and total==index['archive_bytes'],
            'Target provenance mismatch')
    frozen = manifest(identity/'manifest.json',index['manifest_sha256'])
    rosters = load(identity/'frame-ids.json')
    frames = [r['identity'] for r in spec['rows']]
    require(frames==sorted(set(frames)) and set(frames) <= set(rosters['eligible'])
            and spec['excluded']==index['excluded'], 'Target roster mismatch')
    frozen_rows = dict(frozen['frames'])
    prefix = spec['rows'][0]['selected_members'][0].split('/')[0]+'/'
    raw = root/'raw'

    def rawpath(name):
        require(name.startswith(prefix),'Unexpected archive member prefix')
        return raw/member_path(name[len(prefix):])

    for item in spec['shared']:
        path = rawpath(item['name'])
        original = identity/'raw'/path.relative_to(raw)
        check_crc(original,item['size'],item['crc32'])
        linked(path,original)

    missing = {}
    raw_bytes = sum(item['size'] for item in spec['shared'])
    for row in spec['rows']:
        entries = [m for m in frozen_rows[row['identity']] if drive=='dusk_clear_0' or m[0]!='radar']
        require([m[1] for m in entries]==row['selected_members'],'Selected targets differ from manifest')
        raw_bytes += sum(m[3] for m in entries)
        requests = {m['name'] for m in row['members']}
        for kind,name,_,size,crc in entries:
            path = rawpath(name)
            if name in requests:
                missing[name] = (size,crc)
                if path.exists():
                    check_crc(path,size,crc)
            else:
                reused = (LABELS/drive/path.name if kind=='label'
                          else identity/'raw'/path.relative_to(raw))
                check_crc(reused,size,crc)
                linked(path,reused)
    planned_names = [m['name'] for group in spec['ranges'] for m in group['members']]
    require(len(planned_names)==len(missing) and set(planned_names)==set(missing),'Ranges differ from missing roster')
    url = MAC+'/d/'+SHARE+'/files/?p='+quote('/'+archive,safe='')+'&dl=1'

    def fetch(group):
        entries = group['members']
        first,last = group['start'],group['end_exclusive']
        require(0 <= first < last <= total and last-first<=8388608
                and first==entries[0]['start'] and last==entries[-1]['end_exclusive']
                and all(a['end_exclusive']==b['start'] for a,b in zip(entries,entries[1:])),
                'Invalid or noncontiguous planned range')
        for segment in missing_segments(entries, lambda m:rawpath(m['name']).exists()):
            begin, end = segment[0]['start'], segment[-1]['end_exclusive']
            body = read_http(budget,url,end-begin,ranged=(begin,end,total))
            unpacked = [(m,unpack(body,begin,m)) for m in segment]
            for m,data in unpacked:
                require((m['file_size'],m['crc32'])==missing[m['name']],'Range CRC/size provenance mismatch')
                saved(rawpath(m['name']),data)

    ranges = spec['ranges']
    with ThreadPoolExecutor(max_workers=2) as pool:
        for start in range(0,len(ranges),32):
            for _ in pool.map(fetch,ranges[start:start+32]):
                pass
            monitor()
            if start % 256 == 0:
                log(event='target_ranges',drive=drive,done=min(start+32,len(ranges)),
                    total=len(ranges),network_bytes=budget.total)
    converted = convert_target(root, drive, frames, frozen_rows, rawpath, rosters, monitor)
    return dict(frames=len(frames),raw_bytes=raw_bytes,converted_bytes=converted,grid_bytes=0,grid_count=0)


def convert_target(root, drive, frames, frozen_rows, rawpath, rosters, monitor):
    results = root/'processed_data'/drive
    results.mkdir(parents=True,exist_ok=True)
    audit = load(REPO/'runs/cmht-m1-audit/summary.json')['drives'][drive]
    cal = {'Livox':{}}
    for name,key,cal_key in [('front','RGB_L','rgb'),('ir','Thermal_L','ir')]:
        path = root/'raw/calib/camera'/(name+'.json')
        require(file_hash(path)==audit['calibration'][cal_key]['sha256'],'Camera calibration hash differs')
        camera = load(path)
        matrix = np.array(camera['extrinsic']).reshape(4,4)
        np.testing.assert_allclose(matrix[:3,:3].T @ matrix[:3,:3],np.eye(3),atol=1e-10)
        require(np.linalg.det(matrix[:3,:3])>0,'Camera extrinsic reflection')
        intrinsic = np.array(camera['intrinsic']).reshape(3,3)
        require(np.isfinite(intrinsic).all(),'Invalid intrinsic matrix')
        cal['Livox'][key]=matrix
        cal[key]={'intrinsic':intrinsic}
    dusk = drive=='dusk_clear_0'
    ticks = {}
    if dusk:
        adjustment = load(root/'raw/calib/radar/front_points.json')
        require(all(np.count_nonzero(adjustment[k])==0 for k in ('translation','coordinatesOffset','rotation')),
                'Unexpected dusk radar transform')
        cal['Radar']={'Thermal_L':cal['Livox']['Thermal_L'].copy()}
        for k,name in [('rgb','camera/front'),('ir','camera/ir'),('lidar','lidar'),('radar','radar')]:
            series=np.fromstring((root/'raw'/name/'timestamp.txt').read_text(),dtype=np.int64,sep=' ')
            require(len(series)==4929 and np.all(np.diff(series)>0),'Unexpected original dusk timestamp stream')
            ticks[k]=series
    infos = []
    converted = 0
    samples = GEOM/'verified-products/converted/processed_data'/drive
    for frame in frames:
        entries = {m[0]:m for m in frozen_rows[frame]}
        objects = load(rawpath(entries['label'][1]))
        boxes,full,_ = box_arrays(objects)
        if len(boxes):
            np.testing.assert_allclose(full,cuboids(objects),atol=1e-10,rtol=0)
            for key in ['RGB_L','Thermal_L']:
                matrix=cal['Livox'][key]
                camera=dict(intrinsic=cal[key]['intrinsic'],extrinsic=matrix)
                corners=np.array(full).reshape(-1,3)
                uv,depth=project(corners,camera)
                valid=depth>1
                if valid.any():
                    ref=cv2.projectPoints(corners[valid],cv2.Rodrigues(matrix[:3,:3])[0],
                                          matrix[:3,3],cal[key]['intrinsic'],None)[0].reshape(-1,2)
                    np.testing.assert_allclose(uv[valid],ref,atol=1e-8,rtol=0)
        sensor={}
        for kind,folder,feature,alias in [('lidar','LIDAR_LIVOX_Tilted','intensity','livox_path'),
                                          ('radar','RADAR_Tilted','doppler','radar_path')]:
            if kind=='radar' and not dusk:
                continue
            inp=rawpath(entries[kind][1])
            original,counts=read_cloud(inp.read_bytes())
            require(counts['fields'][3] in (('vr','v') if kind=='radar' else ('intensity',)),
                    'Unexpected point feature convention')
            dest=results/folder/('{:04d}.npy'.format(frame))
            dest.parent.mkdir(exist_ok=True)
            prior=samples/folder/dest.name
            if prior.exists():
                linked(dest,prior)
            elif not dest.exists():
                tmp=dest.with_name(dest.stem+'.partial.npy')
                convert_cloud(original,feature,tmp)
                os.link(str(tmp),str(dest))
                tmp.unlink()
            read=np.load(str(dest),allow_pickle=False)
            require(read.dtype.names==('x','y','z',feature) and len(read)==len(original),
                    'Converted point structure differs')
            for i,key in enumerate(read.dtype.names):
                require(read[key].dtype==np.float32 and np.isfinite(read[key]).all(),'Invalid point feature')
                np.testing.assert_array_equal(read[key],original[:,i].astype(np.float32))
            require(dest.stat().st_size<=inp.stat().st_size+256,'Point conversion exceeded budget')
            converted+=dest.stat().st_size
            sensor[alias]=drive+'/'+folder+'/'+dest.name
        for kind,folder,alias,shape in [('rgb','rectified_crop_RGB_L','rgb_left_path',(720,1280,3)),
                                      ('ir','rectified_THERMAL_L','thermal_left_path',(512,640,3))]:
            inp=rawpath(entries[kind][1])
            dest=results/folder/('{:04d}.png'.format(frame))
            dest.parent.mkdir(exist_ok=True)
            raw_pixels=cv2.imread(str(inp),cv2.IMREAD_UNCHANGED)
            require(raw_pixels is not None and raw_pixels.dtype==np.uint8,'Unsupported original image')
            if kind=='rgb':
                linked(dest,inp)
            else:
                prior=samples/folder/dest.name
                if prior.exists():
                    linked(dest,prior)
                elif not dest.exists():
                    tmp=dest.with_name(dest.stem+'.partial.png')
                    camera_payload(inp.read_bytes(),tmp)
                    os.link(str(tmp),str(dest))
                    tmp.unlink()
                require(dest.stat().st_size<=1100000,'Thermal conversion exceeded approved bound')
                converted+=dest.stat().st_size
            pixels=cv2.imread(str(dest),cv2.IMREAD_UNCHANGED)
            expected=np.repeat(raw_pixels[...,None],3,axis=2) if raw_pixels.ndim==2 else raw_pixels
            require(pixels is not None and pixels.shape==shape,'Unexpected camera resolution or channels')
            np.testing.assert_array_equal(pixels,expected)
            sensor[alias]=drive+'/'+folder+'/'+dest.name
        mapped=[CLASSES[obj['obj_type']] for obj in objects]
        infos.append(dict(sample_idx=frame, sequence_name=drive, sequence_len=max(rosters['labeled'])+1,
                          pose=np.eye(4), sensor=sensor, cmht_original=objects,
                          raw_timestamp_ticks={k:int(values[frame]) for k,values in ticks.items()},
                          annos=dict(name=np.array(mapped,dtype=str),gt_boxes_livox=boxes.astype(np.float32))))
        if len(infos)%32==0:
            monitor()
    labels=pickle.dumps(dict(info=infos,meta=dict(calibration=cal)),protocol=4)
    require(len(labels)<=sum(4*next(m[3] for m in frozen_rows[i] if m[0]=='label')+4096 for i in frames),
            'Converted labels exceed approved bound')
    saved(results/'label.pkl',labels)
    reread=pickle.loads((results/'label.pkl').read_bytes())
    require([i['sample_idx'] for i in reread['info']]==frames,'Converted frame completeness failed')
    saved(root/'ImageSets/final/val.txt',(drive+'\n').encode())
    put_json(root/'frame-ids.json',dict(eligible=frames,exclusions=rosters['exclusions']),True)
    return converted+len(labels)


def main():
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('--execute',action='store_true',required=True)
    args=p.parse_args()
    cv2.setNumThreads(1)
    geometry_fixture()
    contract=manifest(RUN/'scoring-contract-v1.json',CONTRACT)
    require(subprocess.check_output(['git','-C',str(SOURCE),'rev-parse','HEAD']).decode().strip()
            ==contract['evaluation']['detector_commit'],'Detector pin differs')
    budget_path=manifest(RECEIPTS/'bulk-budget.json','ab43db8dbe9c5b02679fe87aebff4bb37794bef91ba33def64228ee140e80e0c')
    shard_specs=budget_path['shards']
    require(len(shard_specs)==11 and sum(s['transfer_bytes'] for s in shard_specs)==17413943875,
            'Unexpected acquisition plan envelope')
    plans=[]
    for item in shard_specs:
        plan=manifest(PRIOR/('bulk-shard-%02d.json'%item['shard']),item['plan_sha256'])
        require(plan['shard']==item['shard'] and plan['peak_bytes']==item['peak_bytes'] <= CAP,'Shard cap mismatch')
        plans.append((item,plan))
    for drive,expected in contract['target']['membership_receipts'].items():
        roster=manifest(GEOM/drive/'frame-ids.json',expected)
        planned=[r['identity'] for _,plan in plans if plan.get('drive')==drive for r in plan['rows']]
        require(planned==roster['eligible'],'Combined target membership differs')
    source=manifest(SMOKE/'pilot_manifest.json',contract['source']['manifest_sha256'])
    require([(r['identity'],r['frame_ids']) for _,plan in plans if plan['dataset']=='source' for r in plan['rows']]
            ==[(r['sequence'],r['ids']) for r in source['windows']],'Combined source membership differs')
    ROOT.mkdir(mode=0o700,exist_ok=True)
    with (ROOT/'runner.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        start=monotonic()
        floor=70_000_000_000 if not any(ROOT.glob('shard-*')) else 10_000_000_000
        log(event='preflight',**storage_check(ROOT,0,CAP,floor))
        budget=Budget(ROOT/'network.json',18_000_000_000)
        retained=0
        for item,plan in plans:
            number=item['shard']
            path=ROOT/('shard-%02d'%number)
            if (path/'complete.json').exists():
                receipt=verify_complete(path,item['plan_sha256'])
                retained+=receipt['logical_bytes']
                log(event='verified_reused_completed_shard',shard=number,frames=receipt['summary']['frames'])
                continue
            path.mkdir(mode=0o700,exist_ok=True)
            earlier=budget.total
            begun=monotonic()
            def monitor():
                require(monotonic()-start < 21590,'Acquisition internal time ceiling reached')
                logical,allocated=unique_storage(path)
                available=storage_check(path,max(logical,allocated)+budget_path['scratch_bytes']
                                        +budget_path['reserve_bytes'],CAP,10_000_000_000)
                require(retained+max(logical,allocated) <= PERSISTENT,'Persistent cap reached')
                return available
            monitor()
            summary=(source_rows if plan['dataset']=='source' else target_rows)(path,plan,budget,monitor)
            require(summary['frames']==item['frames'],'Shard frame count differs')
            logical,allocated=unique_storage(path)
            files=collect_files(path)
            require(not any('.partial' in name for name in files),'Transient files remain in shard')
            receipt=dict(summary=summary,logical_bytes=logical,allocated_bytes=allocated,files=files,
                         reused_raw_bytes=plan['reused_raw_bytes'],new_raw_bytes=summary['raw_bytes']-plan['reused_raw_bytes'],
                         bytes_this_invocation=budget.total-earlier,cumulative_http_bytes=budget.total,
                         seconds=round(monotonic()-begun,3),plan_sha256=item['plan_sha256'],**monitor())
            put_json(path/'complete.json',receipt)
            (path/'complete.json').chmod(0o400)
            verify_complete(path,item['plan_sha256'])
            retained+=logical
            log(event='shard_verified',shard=number,**{k:v for k,v in receipt.items() if k!='files'})
        log(event='complete',source_frames=352,target_frames=8996,shards=11,
            transferred=budget.total,seconds=round(monotonic()-start,3))


if __name__=='__main__':
    try:
        main()
    except Exception as exc:
        if isinstance(exc, __import__('requests').RequestException):
            raise RuntimeError('HTTP transport failed ({})'.format(type(exc).__name__)) from None
        raise
