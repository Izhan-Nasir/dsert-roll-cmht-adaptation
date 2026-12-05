"""Audit original CMHT members on Kaggle without staging whole drives."""
import base64
import hashlib
import io
import json
import math
import re
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath
from urllib.parse import quote

import cv2
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from kaggle_cmht_probe import RemoteZIP
from kaggle_intake_probe import MAC, SHARE, WORK, public_error

ARCHIVES = {
    "dusk_clear_0": ("drive_dusk_clear_0.zip", 7283020768),
    "night_rain_0": ("drive_night_rain_0_bag.zip", 8789376433),
    "night_rain_1": ("drive_night_rain_1.zip", 3742185917),
    "night_rain_2": ("drive_night_rain_2.zip", 1226427405),
}
MODES = {"label": ("label", ".json"), "lidar": ("lidar", ".pcd"),
         "radar": ("radar", ".pcd"), "rgb": ("camera/front", ".png"),
         "ir": ("camera/ir", ".png")}
LIMIT = 8_000_000_000
RESERVE = 250_000_000
WIDTH, HEIGHT = 400, 218
EDGES = [(0,1),(1,2),(2,3),(3,0),(4,5),(5,6),(6,7),(7,4),(0,4),(1,5),(2,6),(3,7)]
SIGNS = np.array([[1,1,1],[-1,1,1],[-1,-1,1],[1,-1,1],
                  [1,1,-1],[-1,1,-1],[-1,-1,-1],[1,-1,-1]]) / 2


def member_index(z):
    files = [i for i in z.infolist() if not i.is_dir()]
    roots = {PurePosixPath(i.filename).parts[0] for i in files}
    if len(roots) != 1:
        raise ValueError("Ambiguous drive root")
    root = roots.pop() + "/"
    by_path = {i.filename[len(root):]: i for i in files}
    if len(by_path) != len(files):
        raise ValueError("Duplicate archive member paths")
    streams = {k: {} for k in MODES}
    for path, entry in by_path.items():
        p = PurePosixPath(path)
        if not p.stem.isdecimal():
            continue
        for key, (folder, suffix) in MODES.items():
            if str(p.parent) == folder and p.suffix.lower() == suffix:
                idx = int(p.stem)
                if idx in streams[key]:
                    raise ValueError("Duplicate numerical frame ID in " + key)
                streams[key][idx] = entry
    return by_path, streams


def summarize(values):
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    return [round(float(q), 4) for q in np.percentile(x, [0,50,100])] if len(x) else []


def read_cloud(data):
    tag = re.search(rb"(?m)^DATA[ \t]+(\w+)[ \t]*\r?\n", data)
    if not tag or tag.group(1) != b"binary":
        raise ValueError("Unsupported PCD encoding")
    header = {}
    for line in data[:tag.start()].decode("ascii").splitlines():
        kv = line.split()
        if len(kv) > 1:
            header[kv[0]] = kv[1:]
    fields = header["FIELDS"]
    if fields[:3] != ["x","y","z"] or any(int(x)!=1 for x in header["COUNT"]):
        raise ValueError("Unexpected PCD fields or counts")
    types = {"F":"f","U":"u","I":"i"}
    dtype = np.dtype([(f, "<" + types[t] + n) for f,t,n in zip(fields,header["TYPE"],header["SIZE"])])
    cloud = np.frombuffer(data, dtype=dtype, offset=tag.end())
    if len(cloud) != int(header["POINTS"][0]):
        raise ValueError("PCD point count mismatch")
    if len(fields) != 4 or fields[3] not in ("intensity","vr","v","i"):
        raise ValueError("Unknown point attribute")
    matrix = np.column_stack([cloud[f] for f in fields])
    mask = np.isfinite(matrix).all(axis=1)
    return matrix[mask], {"count":len(matrix), "finite":int(mask.sum()), "fields":fields,
                          "attribute_min_median_max":summarize(matrix[mask,3])}


def cuboids(objs):
    boxes = []
    for obj in objs:
        psr = obj["psr"]
        xyz, scale, angles = [np.asarray([psr[k][i] for i in "xyz"],dtype=float)
                              for k in ("position","scale","rotation")]
        if not np.all(np.isfinite([xyz,scale,angles])) or np.min(scale)<=0:
            raise ValueError("Invalid labeled cuboid")
        # Same Euler order and center convention as the publisher's example.
        rot = Rotation.from_euler("ZYX", angles[::-1])
        boxes.append(rot.apply(SIGNS * scale) + xyz)
    return boxes


def project(xyz, camera):
    k = np.asarray(camera["intrinsic"]).reshape(3,3)
    t = np.asarray(camera["extrinsic"]).reshape(4,4)
    cam = xyz @ t[:3,:3].T + t[:3,3]
    pix = cam @ k.T
    uv = np.divide(pix[:,:2],pix[:,2:3],out=np.zeros_like(pix[:,:2]),where=np.abs(pix[:,2:3])>1.e-8)
    return uv,cam[:,2]


def image_panel(data, xyz, boxes, cam, title):
    frame = cv2.imdecode(np.frombuffer(data,np.uint8),cv2.IMREAD_UNCHANGED)
    if frame is None:
        raise ValueError("Image decoding failed")
    if frame.dtype != np.uint8:
        frame = cv2.normalize(frame,None,0,255,cv2.NORM_MINMAX,dtype=cv2.CV_8U)
    if frame.ndim==2:
        frame=cv2.cvtColor(frame,cv2.COLOR_GRAY2BGR)
    h,w=frame.shape[:2]
    scale=min(WIDTH/w,HEIGHT/h)
    thumb=cv2.resize(frame,(round(w*scale),round(h*scale)),interpolation=cv2.INTER_AREA)
    uv,depth=project(xyz,cam)
    inside=(depth>0.1)&(uv[:,0]>=0)&(uv[:,0]<w)&(uv[:,1]>=0)&(uv[:,1]<h)
    visible=np.flatnonzero(inside)
    selected=visible[::max(1,math.ceil(len(visible)/700))]
    for u,v in np.rint(uv[selected]*scale).astype(int):
        cv2.circle(thumb,(u,v),1,(230,170,20),-1)
    drawn=0
    for box in boxes:
        pix,z=project(box,cam)
        xy=np.clip(np.rint(pix*scale),-1e6,1e6).astype(int)
        seen=False
        for i,j in EDGES:
            if min(z[i],z[j])>0.1:
                ok,p,q=cv2.clipLine((0,0,thumb.shape[1],thumb.shape[0]),tuple(xy[i]),tuple(xy[j]))
                if ok:
                    cv2.line(thumb,p,q,(30,255,70),1,cv2.LINE_AA)
                    seen=True
        drawn+=int(seen)
    panel=np.zeros((HEIGHT,WIDTH,3),np.uint8)
    panel[:thumb.shape[0],:thumb.shape[1]]=thumb
    return panel, {"width":w,"height":h,"lidar_in_view":len(visible),"boxes_drawn":drawn}


def bev_panel(lidar,radar,boxes):
    panel=np.full((HEIGHT,WIDTH,3),22,np.uint8)
    # Equal metric scale. Forward points upward, left is left.
    def uv(xy):
        return np.rint(np.column_stack([WIDTH/2-xy[:,1]*3.1,HEIGHT-23-xy[:,0]*3.1])).astype(int)
    for cloud,color in [(lidar,(130,130,130)),(radar,(40,140,255))]:
        pts=cloud[(cloud[:,0]>=-5)&(cloud[:,0]<=60)&(np.abs(cloud[:,1])<64)]
        xy=uv(pts)
        xy=xy[(xy[:,0]>=0)&(xy[:,0]<WIDTH)&(xy[:,1]>=0)&(xy[:,1]<HEIGHT)]
        panel[xy[:,1],xy[:,0]]=color
    for box in boxes:
        cv2.polylines(panel,[uv(box[:4])],True,(30,255,70),1,cv2.LINE_AA)
    cv2.circle(panel,(WIDTH//2,HEIGHT-23),3,(255,255,255),-1)
    return panel


def storage_plan(by_path, streams, ids):
    metadata = [e for path,e in by_path.items() if path in ("calib/camera/front.json","calib/camera/ir.json","README.txt")
                or path.startswith("calib/radar/") or path in [p+"/timestamp.txt" for p,_ in MODES.values()]]
    meta_bytes=sum(e.file_size for e in metadata)
    groups=[]
    shard=None
    manifest=[]
    for idx in ids:
        entries={k:src[idx] for k,src in streams.items() if idx in src}
        member_bytes=sum(e.file_size for e in entries.values())
        compressed=sum(e.compress_size for e in entries.values())
        scratch=member_bytes+compressed+64_000
        if shard is None or shard["bytes"]+member_bytes+max(shard["scratch"],scratch)+RESERVE>LIMIT:
            shard={"first":idx,"last":idx,"frames":0,"bytes":meta_bytes,"compressed_member_bytes":0,"scratch":0}
            groups.append(shard)
        shard["bytes"]+=member_bytes
        shard["compressed_member_bytes"]+=compressed
        shard["scratch"]=max(shard["scratch"],scratch)
        shard["last"]=idx
        shard["frames"]+=1
        if shard["bytes"]+shard["scratch"]+RESERVE>LIMIT:
            raise ValueError("Single frame exceeds storage cap")
        manifest.append([idx,[[k,e.filename,e.compress_size,e.file_size,e.CRC] for k,e in entries.items()]])
    for shard in groups:
        shard["peak_bound"]=shard["bytes"]+shard["scratch"]+RESERVE
    return groups,manifest,[(e.filename,e.file_size,e.CRC) for e in metadata]


def audit(drive):
    filename,size=ARCHIVES[drive]
    url=f"{MAC}/d/{SHARE}/files/?p={quote('/'+filename,safe='')}&dl=1"
    stream=RemoteZIP(url,size)
    rows=[]
    with zipfile.ZipFile(stream) as z:
        by_path,streams=member_index(z)
        ids=sorted(streams["label"])
        samples=[ids[0],ids[len(ids)//2],ids[-1]]
        if len(set(samples)) != 3:
            raise ValueError("Fewer than three labeled samples")
        shards,manifest,meta=storage_plan(by_path,streams,ids)
        plan=WORK/(drive+"-manifest.json")
        plan.write_text(json.dumps({"archive":filename,"archive_bytes":size,"frames":manifest,"shared_metadata":meta},
                                   separators=(",",":")))
        trace={"archive":filename,"archive_bytes":size,"label_ids":len(ids),
               "stream_files":{k:len(d) for k,d in streams.items()},
               "missing_among_labels":{k:len(set(ids)-d.keys()) for k,d in streams.items()},
               "complete_five_way_ids":len(set.intersection(*(set(d) for d in streams.values()))),
               "shards":shards,"manifest_sha256":hashlib.sha256(plan.read_bytes()).hexdigest(),
               "calibration":{},"timestamps":{},"samples":[]}
        cameras={}
        for key,name in (("rgb","front"),("ir","ir")):
            path="calib/camera/"+name+".json"
            raw=z.read(by_path[path])
            camera=json.loads(raw)
            t=np.asarray(camera["extrinsic"]).reshape(4,4)
            k=np.asarray(camera["intrinsic"]).reshape(3,3)
            err=float(np.max(np.abs(t[:3,:3].T@t[:3,:3]-np.eye(3))))
            if err>1e-4 or not np.allclose(t[3],[0,0,0,1]) or abs(np.linalg.det(t[:3,:3])-1)>1e-4 or min(k[0,0],k[1,1])<=0:
                raise ValueError("Invalid camera calibration: "+path)
            cameras[key]=camera
            trace["calibration"][key]={"path":path,"sha256":hashlib.sha256(raw).hexdigest(),
                                       "rotation_orthogonality_error":err}
        trace["radar_config"]={p:json.loads(z.read(e)) for p,e in by_path.items() if p.startswith("calib/radar/") and p.endswith(".json")}
        ts={}
        for key in ("lidar","radar","rgb","ir"):
            path=MODES[key][0]+"/timestamp.txt"
            if path not in by_path:
                trace["timestamps"][key]={"present":False}
                continue
            times=np.fromstring(z.read(by_path[path]).decode().strip(),sep=" ",dtype=np.int64)
            keys=sorted(streams[key])
            contiguous=keys==list(range(len(keys)))
            trace["timestamps"][key]={"present":True,"lines":len(times),"zero_based_contiguous":contiguous,
                                     "monotone":bool(np.all(np.diff(times)>0)),
                                     "step_ticks_min_median_max":summarize(np.diff(times))}
            if contiguous and len(times)==len(keys) and np.all(np.diff(times)>0):
                ts[key]=times
        if "lidar" in ts:
            for key in ts:
                if len(ts[key])==len(ts["lidar"]):
                    trace["timestamps"][key]["offset_from_lidar_ticks_min_median_max"]=summarize(ts[key]-ts["lidar"])
        if "README.txt" in by_path:
            note=z.read(by_path["README.txt"]).decode(errors="replace").lower()
            trace["readme_declares_unsynced_radar"]=("not synchronized" in note and "radar" in note)
        for idx in samples:
            objs=json.loads(z.read(streams["label"][idx]))
            boxes=cuboids(objs)
            item={"id":idx,"labels":len(objs),"classes":dict(Counter(o["obj_type"] for o in objs)),
                  "missing":[k for k,d in streams.items() if idx not in d]}
            clouds={}
            for key in ("lidar","radar"):
                if idx in streams[key]:
                    clouds[key],item[key]=read_cloud(z.read(streams[key][idx]))
                else:
                    clouds[key]=np.empty((0,4))
            lidar,radar=clouds["lidar"],clouds["radar"]
            # Descriptive spatial proximity only; this cannot establish synchronized acquisition.
            near=radar[(radar[:,0]>0)&(np.hypot(radar[:,0],radar[:,1])<=70),:3]
            if len(lidar) and len(near):
                dist=cKDTree(lidar[:,:3]).query(near)[0]
                item["radar_to_nearest_lidar_median_m"]=round(float(np.median(dist)),3)
            item["timestamp_offset_ticks"]={k:int(t[idx]-ts["lidar"][idx]) for k,t in ts.items()
                                           if "lidar" in ts and idx<min(len(t),len(ts["lidar"]))}
            panels=[]
            for key in ("rgb","ir"):
                if idx in streams[key]:
                    panel,item[key]=image_panel(z.read(streams[key][idx]),lidar[:,:3],boxes,cameras[key],key)
                else:
                    panel=np.zeros((HEIGHT,WIDTH,3),np.uint8)
                    cv2.putText(panel,"File absent",(12,105),0,0.7,(255,255,255),1)
                panels.append(panel)
            panels.append(bev_panel(lidar,radar,boxes))
            band=np.zeros((25,3*WIDTH,3),np.uint8)
            for col,title in enumerate([f"{drive}  {idx:08d}  RGB","Thermal","BEV   orange: radar   green: labels"]):
                cv2.putText(band,title,(col*WIDTH+5,17),cv2.FONT_HERSHEY_SIMPLEX,.48,(255,255,255),1,cv2.LINE_AA)
            rows.append(np.vstack((band,np.hstack(panels))))
            trace["samples"].append(item)
    trace["zip_range_body_bytes"]=stream.transferred
    sheet=np.vstack(rows)
    path=WORK/(drive+"-overlays.jpg")
    if not cv2.imwrite(str(path),sheet,[cv2.IMWRITE_JPEG_QUALITY,88]):
        raise ValueError("Unable to save overlays")
    return trace


def main():
    if not WORK.is_dir() or not Path("/kaggle/input").is_dir():
        raise RuntimeError("Kaggle environment required")
    def guarded(drive):
        try:
            return audit(drive)
        except Exception as exc:
            return {"failed":True,**public_error(exc),"error_message":str(exc)[:240] if "http" not in str(exc).lower() else type(exc).__name__}
    with ThreadPoolExecutor(max_workers=4) as pool:
        records=dict(zip(ARCHIVES,pool.map(guarded,ARCHIVES)))
    (WORK/"audit.json").write_text(json.dumps(records,indent=2,allow_nan=False))
    print("M1_AUDIT "+json.dumps(records,separators=(",",":"),allow_nan=False),flush=True)
    for drive,record in records.items():
        if record.get("failed"):
            continue
        sheet=cv2.imread(str(WORK/(drive+"-overlays.jpg")))
        preview=cv2.resize(sheet,(840,510),interpolation=cv2.INTER_AREA)
        ok,b=cv2.imencode(".jpg",preview,[cv2.IMWRITE_JPEG_QUALITY,62])
        if not ok or len(b)>140000:
            raise ValueError("Unexpected review image size")
        encoded=base64.b64encode(b).decode()
        for i in range(0,len(encoded),3000):
            print(f"M1_PREVIEW {drive} {i} {encoded[i:i+3000]}",flush=True)
    if any(row.get("failed") for row in records.values()):
        raise RuntimeError("Incomplete drive audit; inspect audit.json")

if __name__=="__main__":
    main()
