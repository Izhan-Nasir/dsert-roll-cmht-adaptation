"""Training-only native target audit and checkpoint-based A5 inventory."""
from collections import Counter
import json
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path[:0] = [str(REPO), str(REPO/'runs/local-m4-preparation-20261206-v1'),
                str(REPO/'runs/local-m5-final-20261206-v1')]
from feasibility import audit, prepare_batch, digest, smoke, build, INPUT
from overlays.dsert_a5 import configure_phase, selected_parameters, DENSE, ROI
from qualitative import M3, overlap, inspect, region_mask

from al3d_det.models.fusion_modules.point_to_image_projectionv2 import Point2ImageProjectionV2

HELD = 'night_rain_0'
FEATURE_RANGE = (0.25, 0.50, 0.70)


def read(path):
    return json.loads(path.read_text())


def quantiles(x):
    return np.percentile(x,[0,25,50,75,95,100],axis=0).tolist() if len(x) else []


def scan(items, drive=None):
    best, boxes, density, score, iou = [],[],[],[],[]
    counts = Counter()
    for key,row in items.items():
        if drive is not None and not key.startswith(drive+'/'):
            continue
        with np.load(row['path'],allow_pickle=False) as x:
            g = x['gt_boxes']
            mask = (x['gt_names']=='Vehicle') & region_mask(g)
            g = g[mask]
            a = inspect(g,x)
            i = overlap(g,a['props'])
            best.extend(i.max(axis=1).tolist() if i.shape[1] else [0.]*len(g))
            boxes.extend(g[:,2:6].tolist())
            density.extend(x['gt_lidar_points'][mask].tolist())
            for b,p in a['match'].items():
                iou.append(a['ious'][b,p])
                score.append(a['scores'][p])
            counts.update(gt=len(g), fp=len(a['scores'])-len(a['match']), fn=len(g)-len(a['match']),
                          frames=1, empty_gt=int(not len(g)), empty_top100=int(not len(a['props'])))
    return dict(counts=dict(counts), recall={str(k):float(np.mean(np.array(best)>=k)) for k in FEATURE_RANGE},
                best_iou=quantiles(best), z_lwh=quantiles(boxes), lidar_points_per_gt=quantiles(density),
                scores_matched=quantiles(score), matched_iou=quantiles(iou))


def cloud_summary(paths):
    counts, intensity = [], []
    for path in paths:
        cloud = np.load(str(path),allow_pickle=False)
        counts.append(len(cloud))
        values = cloud['intensity'] if cloud.dtype.names else cloud[:,3]
        assert np.isfinite(values).all()
        intensity.extend(values[::max(1,len(values)//1024)].tolist())
    return dict(files=len(counts), points_per_frame=quantiles(counts), intensity_subsample=quantiles(intensity))


def prepare_model(output, roster, fold):
    source = Path(os.environ['DETECTOR_SOURCE'])
    assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=str(source)).decode().strip()==smoke.REV
    os.chdir(str(source/'detection/tools'))
    smoke.cfg_from_yaml_file(smoke.CONFIG,smoke.cfg)
    for name in (smoke.CONFIG,smoke.cfg.DATA_CONFIG['_BASE_CONFIG_']):
        assert Path(name).read_bytes()==subprocess.check_output(
            ['git','show','HEAD:detection/tools/'+name],cwd=str(source))
    smoke.cfg.ROOT_DIR=source/'detection'
    smoke.cfg.TAG=Path(smoke.CONFIG).stem
    smoke.cfg.EXP_GROUP_PATH='det_model_cfgs/dsert'
    batches=[]
    datasets={}
    for drive in fold['train']:
        for idx in sorted(roster[drive]):
            shard,receipt=roster[drive][idx]
            ds,batch,flags=prepare_batch(datasets,dict(drive=drive,frame=idx,shard=shard,
                 input_receipt_sha256=receipt,roi_seed=2026),HELD)
            if not batch['gt_boxes'].shape[1]:
                continue
            batches.append((drive,idx,batch))
            break
    # Only constructors under test redirect eager tensor placement to CPU.
    # No detector forward is executed with the placement shim.
    project = Point2ImageProjectionV2.grid_to_lidar_unproject
    def cpu_projection(self, *args, **kwargs):
        self.device='cpu'
        return project(self,*args,**kwargs)
    with patch.object(torch.Tensor,'cuda',lambda self,*args,**kwargs:self), \
         patch.object(Point2ImageProjectionV2,'grid_to_lidar_unproject',cpu_projection):
        model=build(smoke.cfg.MODEL,len(smoke.cfg.CLASS_NAMES),ds,flags)
    smoke.coverage(model,Path.home()/'dsert-build/private-source-smoke-20261206-v1/checkpoint_epoch_20.pth',output)
    assert not torch.cuda.is_initialized()
    phase1=configure_phase(model,1)
    phase2=configure_phase(model,2)
    census={k:{'shape':list(v.shape),'count':v.numel(),'group':'dense' if k in phase1 else 'roi'}
            for k,v in phase2.items()}
    assert len(phase2)==len(phase1)+len(selected_parameters(model,ROI))
    return model,batches,census


def target_checks(model,batches,output):
    dense=model.lidar.dense_head
    stride=dense.feature_map_stride
    fs=tuple(int(x//stride) for x in dense.grid_size[:2][::-1])
    receipts=[]
    for drive,idx,batch in batches:
        gt=torch.from_numpy(batch['gt_boxes'])
        tgt=dense.assign_targets(gt,feature_map_size=fs)
        mask=tgt['masks'][0][0].bool()
        assert int(mask.sum())==gt.shape[1]
        heat=tgt['heatmaps'][0][0].numpy()
        encoded=tgt['target_boxes'][0][0][mask].numpy()
        idxs=tgt['inds'][0][0][mask].numpy()
        dec=np.column_stack(((idxs%fs[1]+encoded[:,0])*dense.voxel_size[0]*stride+dense.point_cloud_range[0],
             (idxs//fs[1]+encoded[:,1])*dense.voxel_size[1]*stride+dense.point_cloud_range[1],
             encoded[:,2],np.exp(encoded[:,3:6]),np.arctan2(encoded[:,7],encoded[:,6])))
        original=gt[0,:,:7].numpy()
        np.testing.assert_allclose(dec[:,:6],original[:,:6],atol=1e-5,rtol=1e-6)
        np.testing.assert_allclose(np.cos(dec[:,6]),np.cos(original[:,6]),atol=1e-6)
        np.testing.assert_allclose(np.sin(dec[:,6]),np.sin(original[:,6]),atol=1e-6)
        fig,axs=plt.subplots(1,4,figsize=(12,3.6),constrained_layout=True)
        p=batch['points'][::5]
        axs[0].scatter(p[:,1],p[:,2],s=.1,color='#6b7a8c')
        axs[0].scatter(original[:,0],original[:,1],marker='+',color='#b5422b')
        axs[0].set(xlim=(0,80),ylim=(-40,40),title='Training LiDAR and GT centers',xlabel='Forward (m)')
        for channel,ax in enumerate(axs[1:]):
            ax.imshow(heat[channel],origin='lower',vmin=0,vmax=1,cmap='magma',aspect='auto')
            peak=np.argwhere(heat[channel]==1)
            if len(peak):
                ax.scatter(peak[:,1],peak[:,0],facecolors='none',edgecolors='#34d6cd',s=24)
            ax.set(title=dense.class_names[channel],xlabel='Feature column')
        fig.suptitle('{} / {} · native heatmap targets'.format(drive,idx))
        fig.savefig(str(output/('{}-{}.png'.format(drive,idx))),dpi=200)
        plt.close(fig)
        receipts.append(dict(drive=drive,frame=idx,gt=int(mask.sum()),heatmap_shape=list(heat.shape),
                         channel_peaks=(heat==1).sum(axis=(1,2)).tolist(),
                         max_roundtrip_xyz_lwh=float(abs(dec[:,:6]-original[:,:6]).max())))
    empty=dense.assign_targets(torch.zeros((1,0,8)),feature_map_size=fs)
    assert int(empty['masks'][0].sum())==0 and int(empty['heatmaps'][0].sum())==0
    raw=[dict(pred_boxes=torch.empty((0,7)),pred_scores=torch.empty(0),pred_labels=torch.empty(0,dtype=torch.long))]
    rois,scores,labels=dense.reorder_rois_for_refining(1,raw)
    assert tuple(rois.shape)==(1,1,7) and not rois.any() and not scores.any() and not labels.any()
    return receipts


def main(public,private):
    torch.set_num_threads(2)
    folds,roster=audit()
    fold=next(f for f in folds if f['holdout']==HELD)
    private.mkdir(mode=0o700)
    model,batches,census=prepare_model(private,roster,fold)
    targets=target_checks(model,batches,private)
    items=read(M3/'inputs/scoring-inputs.json')['modes']
    training_drives=fold['train']
    metrics={d:scan(items['CMHT'],d) for d in training_drives}
    classes={}
    clouds={}
    for drive in training_drives:
        counter=Counter()
        paths=[]
        for shard in sorted({s for s,_ in roster[drive].values()}):
            folder=INPUT/('shard-%02d'%shard)
            for path in (folder/'raw/label').glob('*.json'):
                if int(path.stem) in roster[drive]:
                    counter.update(x['obj_type'] for x in read(path))
            paths+=sorted((folder/'processed_data'/drive/'LIDAR_LIVOX_Tilted').glob('*.npy'))
        classes[drive]=dict(counter)
        clouds[drive]=cloud_summary(paths[::max(1,len(paths)//24)][:24])
    paths=sorted(INPUT.glob('shard-0[12]/processed_data/*/*/LIDAR_LIVOX_Tilted/*.npy'))
    assert len(paths)==352
    clouds['S5']=cloud_summary(paths[::max(1,len(paths)//24)][:24])
    report=dict(holdout=HELD,training_drives=training_drives,folds=folds,channels=smoke.cfg.CLASS_NAMES,
                checkpoint_sha256=smoke.CKPT,revision=smoke.REV,census=census,targets=targets,
                cached_proposal_and_final={'S5':scan(items['S5']), **metrics},native_empty_gt_passed=True,
                native_empty_proposal_padding=True,classes=classes,clouds=clouds,
                quantiles=[0,25,50,75,95,100])
    public.write_text(json.dumps(report,indent=2,sort_keys=True,allow_nan=False)+'\n')


if __name__=='__main__':
    main(Path(sys.argv[1]).resolve(),Path(sys.argv[2]).resolve())
