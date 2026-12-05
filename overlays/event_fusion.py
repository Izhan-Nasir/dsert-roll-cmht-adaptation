"""Event-disabled variant of the pinned VoxelWithPointProjectionV2.forward.

The camera_2 branch exits before projection and keeps its zero slot.
Derived from detection/al3d_det/models/fusion_modules/voxel_with_point_projectionv2.py
at 158d3e1dce94ce804405ffbc2291351231431541.
"""
import torch
import torch.nn.functional as F


def forward_without_event(self, batch_dict, point_features, point_coords, layer_name=None, img_conv_func=None):
    """
    카메라별 (N, Cmid) img_voxel을 만든 뒤 채널 concat → (선택)축소/평균 → deform 융합
    """
    N = point_features.shape[0]
    Cmid = self.mid_channels
    if list(self.image_list) != ["camera_0", "camera_1", "camera_2"]:
        raise ValueError("Expected the released camera ordering")

    pts_feats_org = self.pts_key_proj(point_features)

    cam_voxels_list = []  # 각 카메라별 (N, Cmid)

    for cam_key in self.image_list:
        # 카메라별 결과 버퍼
        img_voxels_cam = point_features.new_zeros((N, Cmid))
        if cam_key == "camera_2":
            cam_voxels_list.append(img_voxels_cam)
            continue

        # 투영/그리드 생성
        projection_dict = self.point_projector(
            voxel_coords=point_coords.float(),
            image_scale=self.image_scale[cam_key],
            batch_dict=batch_dict,
            cam_key=cam_key
        )

        batch_size = len(batch_dict['image_shape'][cam_key])
        tta_num = 1
        if (not self.training) and self.double_flip:
            tta_ops = batch_dict["tta_ops"]
            tta_num = len(tta_ops)
            batch_size = batch_size * tta_num

        bs = 1
        for _idx in range(batch_size):
            _idx_key = (_idx // tta_num) if ((not self.training) and self.double_flip) else _idx

            image_feat = batch_dict['image_features'][layer_name + '_feat2d'][cam_key][_idx_key]
            if img_conv_func:
                image_feat = img_conv_func(image_feat.unsqueeze(0))[0]

            raw_shape = tuple(batch_dict['image_shape'][cam_key][_idx_key].cpu().numpy())
            feat_shape = image_feat.shape[-2:]

            if self.image_interp:
                image_feat = F.interpolate(image_feat.unsqueeze(0), size=raw_shape[:2],
                                        mode='bilinear', align_corners=False)[0]

            index_mask = (point_coords[:, 0] == _idx)
            voxel_feat = pts_feats_org[index_mask]  # (n_i, Cmid)

            image_grid = projection_dict['image_grid'][_idx]
            voxel_grid = projection_dict['batch_voxel'][_idx]
            point_mask = projection_dict['point_mask'][_idx]          # (m,)
            image_depth = projection_dict['image_depths'][_idx]

            # 현재 배치 인덱스 subset만 편집
            img_voxels_slice = img_voxels_cam[index_mask]             # (n_i, Cmid)

            voxel_mask = point_mask[:len(voxel_feat)]
            if self.training and ('overlap_mask' in batch_dict):
                overlap_mask = batch_dict['overlap_mask'][_idx]
                is_overlap = overlap_mask[image_grid[:, 1], image_grid[:, 0]].bool()
                if 'depth_mask' in batch_dict:
                    depth_mask = batch_dict['depth_mask'][_idx]
                    depth_range = depth_mask[image_grid[:, 1], image_grid[:, 0]]
                    is_inrange = (image_depth > depth_range[:, 0]) & (image_depth < depth_range[:, 1])
                    is_overlap = is_overlap & (~is_inrange)

                image_grid = image_grid[~is_overlap]
                voxel_grid = voxel_grid[~is_overlap]
                point_mask = point_mask[~is_overlap]
                voxel_mask = voxel_mask & (~is_overlap[:len(voxel_feat)])

            if not self.image_interp:
                image_grid = image_grid.float()
                image_grid[:, 0] *= (feat_shape[1] / raw_shape[1])
                image_grid[:, 1] *= (feat_shape[0] / raw_shape[0])
                image_grid = image_grid.long()

            if image_grid[point_mask].shape[0] > 1:
                image_feat_b = image_feat.unsqueeze(0)                 # (1, C, H, W)
                _, channel_num, h, w = image_feat_b.shape
                flatten_img_feat = image_feat_b.permute(0, 2, 3, 1).reshape(1, h * w, channel_num)

                ref_points = image_grid[point_mask].float()
                ref_points[:, 0] /= feat_shape[1]
                ref_points[:, 1] /= feat_shape[0]
                ref_points = ref_points.reshape(bs, -1, 1, 2)          # (1, L, 1, 2)

                pts_feats = voxel_feat[voxel_mask].reshape(bs, -1, Cmid)
                level_spatial_shapes = pts_feats.new_tensor([(h, w)], dtype=torch.long)
                level_start_index = pts_feats.new_tensor([0], dtype=torch.long)

                fused = self.fuse_blocks(pts_feats, ref_points, flatten_img_feat,
                                        level_spatial_shapes, level_start_index).squeeze(0)  # (L, Cmid)

                # slice에 반영
                img_voxels_slice[voxel_mask] = fused

            # 카메라별 전체 버퍼에 반영
            img_voxels_cam[index_mask] = img_voxels_slice

        # 이 카메라 결과 보관
        cam_voxels_list.append(img_voxels_cam)  # (N, Cmid)
    # ----- 카메라별 (N, Cmid) → concat (N, K*Cmid) -----
    fused_img_voxels = torch.stack(cam_voxels_list, dim=1)  # (N, K*Cmid)
    cam_voxels = self.cam_attn(fused_img_voxels)
    fused_img_voxels = cam_voxels.reshape(cam_voxels.shape[0], -1)

    # 최종 deform 융합
    final_voxelimg_feat = self.fusion_withdeform(fused_img_voxels, point_features)
    return final_voxelimg_feat
