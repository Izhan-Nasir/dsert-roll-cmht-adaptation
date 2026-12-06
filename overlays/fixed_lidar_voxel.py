"""Opt-in fixed-order FP32 mean for the pinned, frozen LiDAR VFE."""
from types import MethodType

import numpy as np
import torch


def fixed_mean(features, inverse, counts):
    """Accumulate each voxel in ascending original filtered point row order."""
    if features.dtype != torch.float32 or features.requires_grad:
        raise ValueError('Expected frozen FP32 input features')
    if not inverse.numel():
        return features.new_empty((0, features.shape[1]))
    n = inverse.numel()
    ordinal = torch.arange(n, device=inverse.device, dtype=torch.int64)
    # Unique keys retain original row order inside each voxel.
    points = features[torch.argsort(inverse.to(torch.int64)*n + ordinal)]
    starts = torch.cumsum(counts, dim=0)-counts
    sorted_counts, voxel_order = torch.sort(counts, descending=True)
    start_rows = starts[voxel_order]
    # Each rank updates one row per active voxel. There are no shared destinations.
    active = np.bincount(sorted_counts.detach().cpu().numpy())[1:][::-1].cumsum()[::-1]
    totals = features.new_zeros((counts.numel(),features.shape[1]))
    for rank,size in enumerate(active):
        totals[:size].add_(points[start_rows[:size]+rank])
    means = totals / sorted_counts[:,None]
    return means[torch.argsort(voxel_order)].contiguous()


def enable_fixed_lidar_mean(vfe, reducer=fixed_mean):
    """Attach only to the verified upstream LiDAR VFE instance."""
    if type(vfe).__name__ != 'DynamicMeanVFE' or vfe.forward.__func__ is not type(vfe).forward:
        raise ValueError('Expected an unmodified pinned LiDAR VFE')
    def forward(layer,batch,**kwargs):
        points=batch['points']
        coords=torch.floor((points[:,1:4]-layer.point_cloud_range[:3])/layer.voxel_size).int()
        mask=((coords>=0)&(coords<layer.grid_size)).all(dim=1)
        points,coords=points[mask],coords[mask]
        merged=(points[:,0].int()*layer.scale_xyz + coords[:,0]*layer.scale_yz
                + coords[:,1]*layer.scale_z + coords[:,2])
        unique,inverse,counts=torch.unique(merged,return_inverse=True,return_counts=True)
        batch['voxel_features']=reducer(points[:,1:].contiguous(),inverse,counts)
        unique=unique.int()
        batch['voxel_coords']=torch.stack((
            torch.div(unique,layer.scale_xyz,rounding_mode='trunc'),
            unique % layer.scale_z,
            torch.div(unique % layer.scale_yz,layer.scale_z,rounding_mode='trunc'),
            torch.div(unique % layer.scale_xyz,layer.scale_yz,rounding_mode='trunc'),
        ),dim=1).contiguous()
        return batch
    vfe.forward=MethodType(forward,vfe)
