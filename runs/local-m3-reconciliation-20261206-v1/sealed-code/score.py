"""Use the sealed predictions and exact native Waymo operator for M3."""
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import sys
from time import perf_counter

os.environ['CUDA_VISIBLE_DEVICES']=''
import cv2
import numpy as np

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[1]
sys.path[:0]=[str(REPO/'scripts'),str(REPO/'runs/local-bulk-acquisition-20261206-v1')]
from bulk_io import load, put_json, require, verify_complete
from cmht_evaluator_fixtures import metric_config
from convert_cmht_geometry import region_mask
from waymo_open_dataset.metrics.ops import py_metrics_ops
from waymo_open_dataset.metrics.python import config_util_py
from waymo_open_dataset.protos import metrics_pb2
from waymo_open_dataset import label_pb2

PRIVATE=Path.home()/'dsert-build/private-m3-frozen-20261206-v1'
SOURCE=('S5','SE','SER')
DRIVES=('dusk_clear_0','night_rain_0','night_rain_1','night_rain_2')
CONFIG=metric_config()
PROTO=metrics_pb2.Config.FromString(CONFIG)
VEHICLE=int(label_pb2.Label.TYPE_VEHICLE)
require(PROTO.matcher_type==metrics_pb2.MatcherProto.TYPE_HUNGARIAN and
        PROTO.iou_thresholds[VEHICLE]==.5 and len(PROTO.score_cutoffs)==101,
        'Unexpected pinned evaluator configuration')
LEVEL=config_util_py.get_breakdown_names_from_config(PROTO).index('OBJECT_TYPE_TYPE_VEHICLE_LEVEL_1')


def collect():
    budget=load(REPO/'runs/local-source-annotation-contract-20261206-v1/bulk-budget.json')['shards']
    results=defaultdict(list)
    for mode in SOURCE+('CMHT',):
        root=PRIVATE/mode
        native=load(root/'resolved-config.json')['config']['CLASS_NAMES']
        vehicle=native.index('Vehicle')+1
        for spec in budget:
            if (spec['dataset']=='target')!=(mode=='CMHT'):
                continue
            shard=root/('shard-%02d'%spec['shard'])
            seal=verify_complete(shard,spec['plan_sha256'])
            records=load(shard/'frames.json')
            require(len(records)==seal['frames']==spec['frames'],'Prediction roster size mismatch')
            for key,entry in records.items():
                name,frame=key.rsplit('/',1)
                with np.load(str(shard/entry['artifact']),allow_pickle=False) as record:
                    gt=record['gt_boxes']
                    pd=record['pred_boxes'][:,:7]
                    valid_gt=(record['gt_names']=='Vehicle') & region_mask(gt)
                    valid_pd=(record['pred_labels']==vehicle) & region_mask(pd)
                    props=record['rois'][0,:,:7]
                    scores=record['roi_scores'][0]
                    valid=np.flatnonzero((props[:,3:6]>0).all(axis=1))
                    top=valid[np.argsort(-scores[valid],kind='mergesort')[:100]]
                    results[name if mode=='CMHT' else mode].append(
                        (name,int(frame),gt[valid_gt],pd[valid_pd],record['pred_scores'][valid_pd],
                         props[top],record['gt_lidar_points'][valid_gt]))
    for k in results:
        results[k].sort(key=lambda x:(x[0],x[1]))
        require(len({(f[0],f[1]) for f in results[k]})==len(results[k]),'Duplicated frames')
    require([len(results[k]) for k in SOURCE+DRIVES]==[352,352,352,3377,3108,1864,647],
            'Frozen population mismatch')
    require(all([(x[0],x[1]) for x in results[k]]==[(x[0],x[1]) for x in results['S5']]
                for k in SOURCE),'Source modes have different original frames')
    return results


def ap(frames):
    gt=np.concatenate([f[2] for f in frames]).astype(np.float32)
    if not len(gt):
        return None
    pred=np.concatenate([f[3] for f in frames]).astype(np.float32)
    if not len(pred):
        return 0.
    def ids(column):
        return np.repeat(np.arange(len(frames),dtype=np.int64),[len(f[column]) for f in frames])
    scores=np.concatenate([f[4] for f in frames]).astype(np.float32)
    result=py_metrics_ops.detection_metrics(
        pred,np.full(len(pred),VEHICLE,np.uint8),scores,ids(3),np.zeros(len(pred),bool),
        gt,np.full(len(gt),VEHICLE,np.uint8),ids(2),np.ones(len(gt),np.uint8),CONFIG)
    value=float(result[0].numpy()[LEVEL])*100
    require(np.isfinite(value),'Native AP is nonfinite')
    return value


def recall_flags(gt, proposals):
    rectangles=[((float(b[0]),float(b[1])),(float(b[3]),float(b[4])),float(np.degrees(b[6])))
                for b in proposals]
    pvol=np.prod(proposals[:,3:6],axis=1)
    matches=[]
    for box in gt:
        volume=np.prod(box[3:6])
        zd=np.maximum(0.,np.minimum(box[2]+box[5]/2,proposals[:,2]+proposals[:,5]/2)
                        -np.maximum(box[2]-box[5]/2,proposals[:,2]-proposals[:,5]/2))
        possible=np.flatnonzero((np.minimum(volume,pvol)>=np.maximum(volume,pvol)*.5) & (zd>0) &
                               (np.linalg.norm(proposals[:,:2]-box[:2],axis=1) <=
                                .5*(np.linalg.norm(proposals[:,3:5],axis=1)+np.linalg.norm(box[3:5]))))
        rect=((float(box[0]),float(box[1])),(float(box[3]),float(box[4])),float(np.degrees(box[6])))
        matched=False
        for index in possible:
            _,polygon=cv2.rotatedRectangleIntersection(rect,rectangles[index])
            if polygon is not None:
                inter=min(volume,pvol[index],abs(cv2.contourArea(polygon))*zd[index])
                if inter >= .5*(volume+pvol[index]-inter):
                    matched=True
                    break
        matches.append(matched)
    return matches


def result(frames):
    value=ap(frames)
    matched=sum(sum(recall_flags(row[2],row[5])) for row in frames)
    gt=sum(len(f[2]) for f in frames)
    pd=sum(len(f[3]) for f in frames)
    empty_gt=sum(not len(f[2]) for f in frames)
    return dict(ap_points=value,frames=len(frames),gt=gt,predictions=pd,empty_gt_frames=empty_gt,
                empty_predictions_frames=sum(not len(f[3]) for f in frames),
                top100_proposals=sum(len(f[5]) for f in frames),proposal_matched_gt=matched,
                proposal_recall=matched/gt if gt else None,
                eligible_gt_with_zero_actual_lidar_points=int(sum(np.count_nonzero(f[6]==0) for f in frames)))


def main():
    start=perf_counter()
    data=collect()
    readings={name:result(data[name]) for name in SOURCE+DRIVES}
    values={name:row['ap_points'] for name,row in readings.items()}
    s5,se,ser=(values[k] for k in SOURCE)
    rows={}
    for i,name in enumerate(DRIVES):
        z=values[name]
        rows[name]=dict(total=s5-z,event=s5-se,additional_radar=se-ser,residual=(se if i==0 else ser)-z)
    mean=lambda key:float(np.mean([x[key] for x in rows.values()]))
    put_json(HERE/'point-estimates.json',dict(readings=readings,contrasts=rows,
             equal_drive_mean=dict(frozen_ap=float(np.mean([values[k] for k in DRIVES])),
                                   total_loss=mean('total'),residual=mean('residual')),
             evaluator_config_sha256=hashlib.sha256(CONFIG).hexdigest(),
             scoring_seconds=perf_counter()-start))


if __name__=='__main__':
    main()
