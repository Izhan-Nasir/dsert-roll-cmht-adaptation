"""Opt-in native CenterHead and LoGo predictor adaptation."""
from contextlib import contextmanager
from unittest.mock import patch

import torch

from functools import partial
from overlays.a5_supervision import assign, dense_loss
from overlays.dsert import _supply_absent_radar
from overlays.dsert_adaptation import configure

DENSE = ('lidar.dense_head.shared_conv', 'lidar.dense_head.heads_list')
ROI = ('lidar.roi_head.cls_layers', 'lidar.roi_head.reg_layers')
CONVS = (torch.nn.Conv1d, torch.nn.Conv2d, torch.nn.Conv3d)


def selected_parameters(model, roots):
    selected = {}
    for root in roots:
        for name, module in model.get_submodule(root).named_modules():
            if isinstance(module, CONVS):
                prefix = '.'.join(part for part in (root, name) if part)
                selected.update((prefix+'.'+key, value) for key,value in module.named_parameters(recurse=False))
    if not selected:
        raise ValueError('A5 active convolution roster is empty')
    return selected


def configure_phase(model, phase):
    if phase not in (1, 2):
        raise ValueError('A5 phase must be 1 or 2')
    configure(model)
    for param in model.parameters():
        param.requires_grad_(False)
    selected = selected_parameters(model, DENSE + ROI if phase == 2 else DENSE)
    for parameter in selected.values():
        parameter.requires_grad_(True)
    return selected


@contextmanager
def local_training(*modules):
    flags = [m.training for m in modules]
    try:
        for module in modules:
            module.training = True
        yield
    finally:
        for module, previous in zip(modules, flags):
            module.training = previous


def native_loss(model, batch, flags, phase):
    if phase not in (1, 2) or model.training or batch['batch_size'] != 1 or not flags.suppress_event:
        raise ValueError('Expected a configured batch-one target episode')
    if any(module.training for module in model.modules()):
        raise ValueError('Frozen stochastic and normalization layers must be in evaluation mode')
    lidar = model.lidar
    dense, roi = lidar.dense_head, lidar.roi_head
    if not dense.predict_boxes_when_training:
        raise RuntimeError('Native CenterHead is missing the proposal producer')
    with torch.no_grad():
        batch = model.camera.img_backbone(batch)
        batch = model.camera.thermal_backbone(batch)
        skipped = (lidar.vfe_radar, lidar.backbone3d_radar, lidar.map_to_bev_radar, lidar.backbone2d_radar)
        for module in lidar.module_list:
            if module is dense:
                break
            if flags.suppress_radar:
                if module in skipped:
                    continue
                if module is lidar.lidar_radar_union:
                    _supply_absent_radar(lidar, batch)
            batch = lidar(batch, module)
        else:
            raise RuntimeError('Pinned CenterHead boundary absent')
    # Preserve differentiable heatmap/regression fields. Only native decode
    # and NMS consume detached values. ROI targets see these same proposals.
    decode = dense.generate_predicted_boxes
    targets = partial(assign, dense, dense.assign_targets)
    with local_training(dense), patch.object(dense,'generate_predicted_boxes',torch.no_grad()(decode)), \
         patch.object(dense,'assign_targets',targets):
        batch = lidar(batch, dense)
    if any(batch[name].requires_grad for name in ('rois','roi_scores','roi_labels')):
        raise RuntimeError('Unexpected proposal-autograd edge')
    loss, components = dense_loss(dense)
    components.update(dense.a5_target_counts)
    if phase == 2:
        valid = (batch['rois'][0,:,3:6]>0).all(dim=-1)
        supported = (batch['roi_labels'][0]==1) | (batch['roi_labels'][0]==2)
        keep = valid & supported
        components['roi_skip_empty'] = int(not valid.any())
        components['roi_skip_unsupported'] = int(valid.any() and not keep.any())
        if keep.any():
            for key in ('rois','roi_scores','roi_labels'):
                batch[key] = batch[key][:,keep]
            with local_training(roi):
                batch = lidar(batch, roi)
            roi_loss, components = roi.get_loss(components)
            loss = loss+roi_loss
    return loss, components, batch
