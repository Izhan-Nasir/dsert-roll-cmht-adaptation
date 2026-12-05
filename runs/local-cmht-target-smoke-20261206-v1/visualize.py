"""Render private target-sample diagnostics without running the detector."""
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np

repo = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(repo/"scripts"))
from convert_cmht_geometry import box_arrays, frame_file, project, image_panel, bev_panel, read_cloud
from kaggle_cmht_audit import EDGES, WIDTH, HEIGHT

COLORS = {"gt": (30,255,70), "proposals": (0,155,255), "final": (220,110,255)}
FRAMES = {"dusk_clear_0":90,"night_rain_0":0,"night_rain_1":0,"night_rain_2":326}


def as_objects(boxes):
    return [dict(psr=dict(position=dict(zip("xyz",box[:3])),scale=dict(zip("xyz",box[3:6])),
                          rotation=dict(x=0.,y=0.,z=float(box[6])))) for box in boxes]


def camera_boxes(panel, corners, camera, width, height, color):
    scale = min(WIDTH/width, HEIGHT/height)
    n = 0
    for xyz in corners:
        uv, depth = project(xyz,camera)
        coords = np.clip(np.rint(uv*scale),-1e6,1e6).astype(int)
        seen = False
        for i,j in EDGES:
            if min(depth[i],depth[j]) <= .1:
                continue
            ok,a,b = cv2.clipLine((0,0,round(width*scale),round(height*scale)),tuple(coords[i]),tuple(coords[j]))
            if ok:
                cv2.line(panel,a,b,color,1,cv2.LINE_AA)
                seen = True
        n += int(seen)
    return n


def bev_boxes(panel, corners, color):
    for box in corners:
        xy = box[:4,:2]
        coords = np.rint(np.column_stack((WIDTH/2-xy[:,1]*3.1,HEIGHT-23-xy[:,0]*3.1))).astype(np.int32)
        cv2.polylines(panel,[coords],True,color,1,cv2.LINE_AA)


if __name__ == "__main__":
    private,evidence = map(Path,sys.argv[1:])
    receipts={}
    for drive,frame in FRAMES.items():
        raw=private/drive/"raw"
        result=private/"target-smoke-v1"/drive
        if not (result/"verified-target-forward.json").is_file():
            continue
        objects=json.loads(frame_file(raw,"label",frame).read_text())
        _,gt,_=box_arrays(objects)
        lidar,_=read_cloud(frame_file(raw,"lidar",frame).read_bytes())
        with np.load(str(result/"private-outputs.npz"),allow_pickle=False) as saved:
            rois=saved["rois"][0]
            _,proposals,_=box_arrays(as_objects(rois[(rois[:,3:6]>0).all(1)]))
            _,preds,_=box_arrays(as_objects(saved["pred_boxes"]))
        panels,coverage=[],{}
        for cam,calib in (("rgb","front"),("ir","ir")):
            camera=json.loads((raw/"calib/camera"/(calib+".json")).read_text())
            panel,stats=image_panel(frame_file(raw,cam,frame).read_bytes(),lidar[:,:3],gt,camera,cam)
            coverage[cam]={"gt":stats["boxes_drawn"]}
            for key,boxes in (("proposals",proposals),("final",preds)):
                coverage[cam][key]=camera_boxes(panel,boxes,camera,stats["width"],stats["height"],COLORS[key])
            panels.append(panel)
        bev=bev_panel(lidar,np.empty((0,4)),gt)
        for key,boxes in (("proposals",proposals),("final",preds)):
            bev_boxes(bev,boxes,COLORS[key])
        legend=np.zeros((48,3*WIDTH,3),np.uint8)
        cv2.putText(legend,drive+" frame "+str(frame)+"   RGB / thermal / BEV",(5,17),0,.52,(255,255,255),1)
        for i,key in enumerate(("gt","proposals","final")):
            cv2.putText(legend,key,(5+180*i,39),0,.5,COLORS[key],1)
        path=result/"diagnostic-overlay.png"
        assert cv2.imwrite(str(path),np.vstack((legend,np.hstack(panels+[bev]))))
        receipts[drive]=dict(frame=frame,camera_visible_counts=coverage,path=str(path),
                             bytes=path.stat().st_size,sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    (evidence/"private-overlay-receipts.json").write_text(json.dumps(receipts,indent=2)+"\n")
