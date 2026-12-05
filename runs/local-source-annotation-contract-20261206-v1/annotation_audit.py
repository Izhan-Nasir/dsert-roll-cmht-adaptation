"""Audit pinned source annotations and compare label support on frozen target IDs."""
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import pickle5

repo=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(repo/"scripts"))
from convert_cmht_geometry import CLASSES, box_arrays, region_mask

home=Path.home()/"dsert-build"
source_smoke=home/"private-source-smoke-20261206-v1"
source=home/"private-source-annotation-contract-20261206-v1"
target=home/"private-cmht-label-audit-v1"
geometry=home/"private-cmht-geometry-20261206-v1"
evidence=Path(__file__).resolve().parent
ANGLES_RAD=[35.,25.,35.]
RADII=[70.,70.,50.]
REGIONS=["primary_35deg_70m","alternative_25deg_70m","alternative_35deg_50m"]


def percentiles(values):
    return [float(v) for v in np.percentile(values,[0,25,50,75,95,99,100],axis=0)] if len(values) else []


def supported(boxes, calibration):
    seen={}
    xyz=np.column_stack((boxes[:,:3],np.ones(len(boxes))))
    for cam,(extr,intr,w,h) in calibration.items():
        points=xyz @ extr[:3,:].T
        image=points @ intr.T
        positive=image[:,2]>0
        pix=image[positive,:2]/image[positive,2:]
        seen[cam]=int(((pix[:,0]>=0)&(pix[:,0]<w)&(pix[:,1]>=0)&(pix[:,1]<h)).sum())
    return seen


class Counts:
    def __init__(self):
        self.frames=0
        self.classes=Counter()
        self.difficulty=Counter()
        self.difficulty_v=Counter()
        self.rules=Counter()
        self.centers=[]
        self.regional_counts=Counter()
        self.empty=Counter()
        self.dim=[]
        self.yaw=[]
        self.visibility=Counter()

    def add(self, names, boxes, vehicle, difficulty=None, calibration=None):
        self.frames+=1
        self.classes.update(names)
        if difficulty is None:
            difficulty=["missing"]*len(names)
        self.difficulty.update(difficulty)
        self.difficulty_v.update(d for d,v in zip(difficulty,vehicle) if v)
        b=boxes[vehicle]
        self.dim.extend(b[:,3:6])
        self.yaw.extend(b[:,6])
        r=np.hypot(b[:,0],b[:,1])
        az=np.arctan2(b[:,1],b[:,0])
        self.centers.extend(zip(r,np.degrees(az)))
        primary=region_mask(b)
        self.rules.update(behind=int((b[:,0]<0).sum()),outside_azimuth=int((abs(az)>np.nextafter(np.deg2rad(35.),np.inf)).sum()),
                          outside_radius=int((r>np.nextafter(70.,np.inf)).sum()),outside_union=int((~primary).sum()))
        if calibration is not None:
            self.visibility.update(supported(b[primary],calibration))
        for key,a,max_r in zip(REGIONS,ANGLES_RAD,RADII):
            keep=(b[:,0]>=0)&(abs(az)<=np.nextafter(np.deg2rad(a),np.inf))&(r<=np.nextafter(max_r,np.inf))
            if key==REGIONS[0]:
                assert np.array_equal(keep,primary)
            self.regional_counts[key]+=int(keep.sum())
            self.empty[key]+=int(not keep.any())

    def result(self):
        arr=np.asarray(self.centers).reshape(-1,2)
        return dict(frames=self.frames,classes=dict(self.classes),original_difficulty=dict(self.difficulty),
                    vehicle_difficulty=dict(self.difficulty_v),vehicles=len(arr),region_counts=dict(self.regional_counts),
                    empty_in_region_frames=dict(self.empty),primary_removal_nonexclusive=dict(self.rules),
                    geometric_centers_visible_in_primary=dict(self.visibility),
                    range_m=percentiles(arr[:,0]),signed_azimuth_deg=percentiles(arr[:,1]),
                    dimensions_lwh_m={k:percentiles(np.asarray(self.dim).reshape(-1,3)[:,i]) for i,k in enumerate(("l","w","h"))},
                    yaw_rad=percentiles(self.yaw))


def source_audit():
    manifest=json.loads((source_smoke/"pilot_manifest.json").read_text())
    receipts=[json.loads(l) for l in (evidence/"acquisition.jsonl").read_text().splitlines()][:-1]
    assert len(receipts)==22 and all(d["status"]=="PASS" for d in receipts)
    hashes={d["path"]:d["sha256"] for d in receipts}
    overall=Counts()
    weather=defaultdict(Counts)
    weather_sequences=Counter()
    links=[]
    time_counts=Counter()
    for w in manifest["windows"]:
        name=w["sequence"]
        blob=(source/"labels"/name/"label.pkl").read_bytes()
        assert sha256(blob).hexdigest()==hashes[name+"/label.pkl"]
        obj=pickle5.loads(blob)
        by_id={i["sample_idx"]:i for i in obj["info"]}
        assert len(by_id)==len(obj["info"])
        group=name.split("/")[0]
        assert obj["meta"]["weather"] == group
        weather_sequences[group]+=1
        cameras={}
        for cam in ("RGB_L","Thermal_L"):
            cal=obj["meta"]["calibration"]
            width,height=cal[cam]["shape"]
            cameras[cam]=(np.asarray(cal["Livox"][cam]),np.asarray(cal[cam]["intrinsic"]),width,height)
        for idx in w["ids"]:
            i=by_id[idx]
            assert i["sequence_name"]==name
            expected={p for p,_ in w["files"] if not p.endswith("/label.pkl") and Path(p).stem==str(idx).zfill(4)}
            observed={i["sensor"][k] for k in ("rgb_left_path","thermal_left_path","event_left_path","livox_path","radar_path")}
            assert len(expected)==5 and expected==observed
            ann=i["annos"]
            names=ann["name"].tolist()
            boxes=np.asarray(ann["gt_boxes_livox"]).reshape(len(names),-1) if names else np.zeros((0,9))
            assert np.isfinite(boxes).all() and (boxes[:,3:6]>0).all()
            np.testing.assert_allclose(boxes[:,:3],np.asarray(ann["location"]).reshape(-1,3),atol=1e-6)
            np.testing.assert_allclose(boxes[:,3:6],np.asarray(ann["dimensions"]).reshape(-1,3),atol=1e-6)
            delta=boxes[:,6]-np.asarray(ann["heading_angles"]).reshape(-1)
            assert np.allclose(np.arctan2(np.sin(delta),np.cos(delta)),0,atol=1e-6)
            difficulty=None
            if ann.get("difficulty") is not None:
                difficulty=[str(x) for x in np.broadcast_to(ann["difficulty"],(len(names),))]
            mask=np.asarray([cls=="Vehicle" for cls in names],dtype=bool)
            for bucket in (overall,weather[group]):
                bucket.add(names,boxes,mask,difficulty,cameras)
            time_counts[type(i.get("time_stamp")).__name__]+=1
            links.append(dict(sequence=name,id=idx,sample_idx=int(i["sample_idx"]),
                              frame_idx=str(i["frame_idx"]),timestamp=str(i.get("time_stamp"))))
    assert overall.frames==352
    (source/"identity-audit.json").write_text(json.dumps(links,indent=2)+"\n")
    return dict(overall=overall.result(),weather={k:v.result() for k,v in sorted(weather.items())},
                weather_sequences=dict(weather_sequences),timestamp_types=dict(time_counts),
                identity_sha256=sha256((source/"identity-audit.json").read_bytes()).hexdigest())


def target_audit():
    overall=Counts()
    drives={}
    for drive in ("dusk_clear_0","night_rain_0","night_rain_1","night_rain_2"):
        root=geometry/drive
        eligible=json.loads((root/"frame-ids.json").read_text())["eligible"]
        manifest=json.loads((root/"manifest.json").read_text())
        rows={i:next(n for typ,n,_,_,_ in parts if typ=="label") for i,parts in manifest["frames"]}
        cameras={}
        for key,cam,width,height in (("front","RGB_L",1280,720),("ir","Thermal_L",640,512)):
            meta=json.loads((root/"raw/calib/camera"/(key+".json")).read_text())
            cameras[cam]=(np.asarray(meta["extrinsic"]).reshape(4,4),np.asarray(meta["intrinsic"]).reshape(3,3),
                          width,height)
        local=Counts()
        for idx in eligible:
            objects=json.loads((target/drive/Path(rows[idx]).name).read_text())
            boxes,_,_=box_arrays(objects)
            names=[o["obj_type"] for o in objects]
            mask=np.asarray([CLASSES.get(name)=="Vehicle" for name in names],dtype=bool)
            for bucket in (overall,local):
                bucket.add(names,boxes,mask,calibration=cameras)
        drives[drive]=local.result()
    assert overall.frames==8996 and overall.regional_counts[REGIONS[0]]==6648
    return dict(overall=overall.result(),drives=drives)


if __name__=="__main__":
    result=dict(percentile_labels=[0,25,50,75,95,99,100],source=source_audit(),target=target_audit())
    (evidence/"annotation-support.json").write_text(json.dumps(result,indent=2,sort_keys=True)+"\n")
