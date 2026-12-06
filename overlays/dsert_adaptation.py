"""Opt-in native-target adaptation path; frozen inference is untouched."""
from types import MethodType

import torch

from overlays.dsert import _supply_absent_radar
from overlays.event_fusion import forward_without_event


def configure(model):
    model.eval()
    roi=model.lidar.roi_head
    for fusion in (roi.crossattention_head,roi.crossattention_pointhead):
        fusion.forward=MethodType(forward_without_event,fusion)
    return model


def native_loss(model,batch,flags):
    """Run native dense + ROI objectives, differentiating only the ROI path."""
    if not flags.suppress_event or model.training or batch['batch_size']!=1:
        raise ValueError('Expected explicit target episode and eval-mode model')
    lidar=model.lidar
    dense,roi=lidar.dense_head,lidar.roi_head
    previous=[module.training for module in (lidar,dense,roi)]
    try:
        # Set only the modules whose own branch controls target assignment.
        # Do not recurse through normalization or stochastic layers.
        lidar.training=dense.training=roi.training=True
        with torch.no_grad():
            batch=model.camera.img_backbone(batch)
            batch=model.camera.thermal_backbone(batch)
            skipped=(lidar.vfe_radar,lidar.backbone3d_radar,lidar.map_to_bev_radar,lidar.backbone2d_radar)
            for module in lidar.module_list:
                if module is roi:
                    break
                if flags.suppress_radar:
                    if module in skipped:
                        continue
                    if module is lidar.lidar_radar_union:
                        _supply_absent_radar(lidar,batch)
                batch=lidar(batch,module)
            else:
                raise RuntimeError('Pinned ROI boundary absent')
        # Native ROI target sampling handles background-only GT and
        # upstream padded zero proposals. No frame substitution is done.
        batch=lidar(batch,roi)
        return lidar(batch,end=True)
    finally:
        for module,flag in zip((lidar,dense,roi),previous):
            module.training=flag
