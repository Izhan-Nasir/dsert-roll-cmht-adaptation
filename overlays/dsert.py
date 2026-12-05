"""Opt-in missing-modality overlay for the pinned DSERT detector."""
from copy import copy
from dataclasses import dataclass
from pathlib import Path
from types import MethodType

import numpy as np
import spconv.pytorch as spconv
import torch

from al3d_det.datasets.dsert.dsert_dataset import DSERTTrainingDataset
from al3d_det.models import build_network
from overlays.event_fusion import forward_without_event


@dataclass(frozen=True)
class Interventions:
    suppress_event: bool = False
    suppress_radar: bool = False


def _images_without_event(self, current_idx, idx_list):
    # Use the upstream image decoder and calibration logic for RGB and thermal.
    view = copy(self)
    view.infos = list(self.infos)
    for idx in idx_list:
        info = dict(self.infos[idx])
        info["sensor"] = dict(info["sensor"])
        info["sensor"].pop("event_left_path", None)
        view.infos[idx] = info
    return DSERTTrainingDataset.get_images_and_params(view, current_idx, idx_list)


def _points_without_radar(self, idx_list):
    infos, lidar, radar = [], [], []
    for idx in idx_list:
        info = self.infos[idx]
        loaded = np.load(str(Path(self.data_path) / info["sensor"]["livox_path"]), allow_pickle=False)
        features = np.stack([loaded[key] for key in ("x", "y", "z", "intensity")], axis=-1)
        # Preserve the upstream LiDAR sentinel. Neither radar sentinel is created.
        lidar.append(np.concatenate([features, np.array([[10., 0., 0., 0.]])], axis=0))
        radar.append(np.empty((0, 4), dtype=np.float32))
        infos.append(info)
    return infos, lidar, radar


def configure_dataset(dataset, interventions):
    if interventions.suppress_event:
        dataset.get_images_and_params = MethodType(_images_without_event, dataset)
    if interventions.suppress_radar:
        dataset.get_infos_and_points = MethodType(_points_without_radar, dataset)
        queue = dataset.data_processor.data_processor_queue
        without_radar = [processor for processor in queue
                         if processor.keywords["config"].get("POINTS_KEY") != "points_radar"]
        if len(queue) - len(without_radar) != 3:
            raise ValueError("Unexpected radar processor configuration")
        dataset.data_processor.data_processor_queue = without_radar
    return dataset


def _empty_sparse(source):
    return spconv.SparseConvTensor(source.features.new_zeros((0, source.features.shape[1])),
                                   source.indices.new_empty((0, source.indices.shape[1])),
                                   source.spatial_shape, source.batch_size)


def _supply_absent_radar(lidar, batch):
    spatial = batch["spatial_features_2d"]
    radar_branch = lidar.backbone2d_radar
    if spatial.shape[1] != radar_branch.num_bev_features or radar_branch.fusion.bias is not None:
        raise ValueError("Unexpected released radar fusion interface")
    radar = torch.zeros_like(spatial)
    batch["spatial_features_2d_radar"] = radar
    # Radar occupies the first half of the original dense fusion input.
    batch["spatial_features_2d"] = radar_branch.fusion(torch.cat((radar, spatial), dim=1))

    if lidar.lidar_radar_union.fill != 0.0:
        raise ValueError("Sparse union must use exact zero fill")
    batch["multi_scale_3d_features_radar"] = {
        key: _empty_sparse(value) for key, value in batch["multi_scale_3d_features"].items()
    }
    batch["encoded_spconv_tensor_radar"] = _empty_sparse(batch["encoded_spconv_tensor"])


def _forward_with_suppression(self, batch, interventions):
    if self.training:
        raise RuntimeError("The suppression overlay is approved for evaluation only")
    batch = self.camera.img_backbone(batch)
    batch = self.camera.thermal_backbone(batch)
    if not interventions.suppress_event:
        batch = self.camera.event_backbone(batch)
    lidar = self.lidar
    skipped = (lidar.vfe_radar, lidar.backbone3d_radar, lidar.map_to_bev_radar, lidar.backbone2d_radar)
    for module in lidar.module_list:
        if interventions.suppress_radar:
            if module in skipped:
                continue
            if module is lidar.lidar_radar_union:
                _supply_absent_radar(lidar, batch)
        batch = lidar(batch, module)
    return lidar(batch, end=True)


def build(model_cfg, num_class, dataset, interventions=Interventions()):
    model = build_network(model_cfg, num_class, dataset)
    if interventions.suppress_event:
        for fusion in (model.lidar.roi_head.crossattention_head,
                       model.lidar.roi_head.crossattention_pointhead):
            fusion.forward = MethodType(forward_without_event, fusion)
    if interventions.suppress_event or interventions.suppress_radar:
        model.forward = lambda batch: _forward_with_suppression(model, batch, interventions)
    return model
