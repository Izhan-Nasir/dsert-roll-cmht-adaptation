"""CPU tensor checks with pinned heads and native losses, no detector forward."""
import json
from pathlib import Path
import sys

import torch

from cpu_audit import HELD, audit, prepare_model
from overlays.a5_supervision import assign, dense_loss, select
from overlays.dsert_a5 import configure_phase, local_training


def norm(x):
    assert x is not None and torch.isfinite(x).all()
    return float(x.norm())


def main(private, receipt):
    torch.set_num_threads(2)
    torch.manual_seed(2026)
    folds, roster = audit()
    private.mkdir(mode=0o700)
    model,_,census=prepare_model(private,roster,next(f for f in folds if f['holdout']==HELD))
    dense=model.lidar.dense_head
    roi=model.lidar.roi_head
    active=configure_phase(model,2)
    assert sum(p.numel() for p in configure_phase(model,1).values())==485963
    active=configure_phase(model,2)
    assert sum(p.numel() for p in active.values())==750163
    frozen={k:v.clone() for k,v in model.state_dict().items() if k not in active}
    snapshot={n:p.detach().clone() for n,p in active.items()}
    stride=dense.feature_map_stride
    width=dense.shared_conv[0].in_channels
    dx,dy=(v*stride for v in dense.voxel_size[:2])
    x0,y0=dense.point_cloud_range[:2]
    gt=torch.tensor([[[x0+4.25*dx,y0+4.5*dy,0.,4.,2.,1.5,.25,1.]]],dtype=torch.float32)
    features=torch.randn(1,width,12,12)
    before=[x.detach().clone() for x in dense.shared_conv(features)]
    with local_training(dense):
        dense.forward_ret_dict['target_dicts']=assign(dense,dense.assign_targets,gt,feature_map_size=(12,12))
        dense.forward_ret_dict['pred_dicts']=[head(dense.shared_conv(features)) for head in dense.heads_list]
        logits=dense.forward_ret_dict['pred_dicts'][0]['hm']
        logits.retain_grad()
        loss,log=dense_loss(dense)
    (loss/4).backward()
    assert logits.grad[:, :2].abs().sum()>0 and not logits.grad[:, 2].any()
    boxes=gt[0].repeat(6,1)
    boxes[:,0]=torch.tensor([x0,x0-.1,x0+12*dx,x0+11.875*dx,x0+.45*dx,x0+.75*dx])
    boxes[:,1]=float(y0+.5*dy)
    boxes[-1,-1]=3
    kept,xy=select(boxes,(12,12),dense.voxel_size,dense.point_cloud_range,stride)
    assert len(kept)==2 and kept[0,0]==boxes[3,0] and kept[1,0]==boxes[4,0]
    targets=assign(dense,dense.assign_targets,boxes.unsqueeze(0),feature_map_size=(12,12))
    assert targets['heatmaps'][0].max()==1 and targets['masks'][0].sum()==2
    assert torch.allclose(targets['target_boxes'][0][0,:2,:2]+xy.floor(),xy)
    empty=assign(dense,dense.assign_targets,boxes[1:3].unsqueeze(0),feature_map_size=(12,12))
    assert not empty['heatmaps'][0].any() and not empty['masks'][0].any()
    dense_norms={k:norm(p.grad) for k,p in active.items() if k.startswith('lidar.dense_head.')}
    assert all(p.grad is None for k,p in active.items() if k.startswith('lidar.roi_head.'))
    assert any('hm.' in k and v>0 for k,v in dense_norms.items())
    assert any('dim.' in k and v>0 for k,v in dense_norms.items())
    assert all(torch.equal(v,q.detach()) for v,q in zip(before,dense.shared_conv(features)))

    rois=torch.tensor([[[10.,0.,0.,4.,2.,1.5,0.],[12.,2.,0.,4.,2.,1.5,0.]]])
    targets=rois.clone()
    targets[:,0,0]+=.25
    canonical=targets.clone()
    canonical[:,:,:3]-=rois[:,:,:3]
    shared=torch.randn(2,roi.cls_layers[0].in_channels,1)
    roi.forward_ret_dict=dict(
        rois=rois,gt_of_rois=canonical,gt_of_rois_src=targets,
        reg_valid_mask=torch.tensor([[1,0]]),rcnn_cls_labels=torch.tensor([[.85,0.]]),
        rcnn_cls=roi.cls_layers(shared).transpose(1,2).squeeze(1),
        rcnn_reg=roi.reg_layers(shared).transpose(1,2).squeeze(1))
    roi_loss,roi_log=roi.get_loss()
    (roi_loss/4).backward()
    assert all(torch.equal(v,model.state_dict()[k]) for k,v in frozen.items())
    roi_norms={k:norm(p.grad) for k,p in active.items() if k.startswith('lidar.roi_head.')}
    assert any('.cls_layers.' in k and v>0 for k,v in roi_norms.items())
    assert any('.reg_layers.' in k and v>0 for k,v in roi_norms.items())
    assert roi_log['rcnn_loss_corner']>0
    assert all(p.grad is None for n,p in model.named_parameters() if n not in active)
    assert all(torch.equal(snapshot[n],p) for n,p in active.items())
    # Native subsampling categories and no-valid-ROI padding are distinct.
    torch.manual_seed(2026)
    indices=roi.proposal_target_layer.subsample_rois(torch.zeros(1))
    assert len(indices)==roi.model_cfg.TARGET_CONFIG.ROI_PER_IMAGE and not indices.any()
    receipt.write_text(json.dumps(dict(dense_losses=log,roi_losses=roi_log,dense_norms=dense_norms,
                       roi_norms=roi_norms,background_indices=len(indices),trainable_names=len(census),
                       optimizer_steps=0,gpu_forwards=0),indent=2,sort_keys=True)+'\n')


if __name__=='__main__':
    main(Path(sys.argv[1]).resolve(),Path(sys.argv[2]).resolve())
