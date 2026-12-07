"""A5-only training target filtering and channel support."""
import torch


def select(gt, shape, voxel, origin, stride):
    columns = gt.new_tensor(shape[::-1])
    xy = (gt[:, :2] - gt.new_tensor(origin[:2])) / (gt.new_tensor(voxel[:2]) * stride)
    valid = torch.isfinite(gt).all(1) & (gt[:, 3:6] > 0).all(1)
    valid &= ((xy >= 0) & (xy < columns)).all(1)
    valid &= (gt[:, -1] == 1) | (gt[:, -1] == 2)
    winners = {}
    for index in valid.nonzero().flatten().tolist():
        cell = tuple(xy[index].long().tolist())
        distance = float(((xy[index] - xy[index].floor() - .5)**2).sum())
        if cell not in winners or (distance,index) < winners[cell]:
            winners[cell] = distance,index
    indices = sorted(pair[1] for pair in winners.values())
    return gt[indices], xy[indices]


def assign(dense, native, gt_boxes, feature_map_size, **kwargs):
    if gt_boxes.shape[0] != 1 or len(dense.class_names_each_head) != 1:
        raise ValueError('A5 expects batch one and one released dense head')
    gt, xy = select(gt_boxes[0], feature_map_size, dense.voxel_size,
                    dense.point_cloud_range, dense.feature_map_stride)
    targets = native(gt.unsqueeze(0), feature_map_size=feature_map_size, **kwargs)
    count = int(targets['masks'][0].sum())
    if count != len(gt):
        raise RuntimeError('Native target capacity or valid-target coverage changed')
    targets['target_boxes'][0][0, :count, :2] = xy - xy.floor()
    dense.a5_target_counts = dict(positive=count, ignored=len(gt_boxes[0])-count)
    return targets


def dense_loss(dense):
    # Native focal normalization now counts only supported-class positives.
    state = dense.forward_ret_dict
    pred = state['pred_dicts'][0]
    heat = state['target_dicts']['heatmaps']
    if dense.class_names != ['Vehicle', 'Pedestrian', 'Bike']:
        raise ValueError('A5 class support policy expects released channel order')
    original = pred['hm'], heat[0]
    try:
        pred['hm'], heat[0] = original[0][:, :2], original[1][:, :2]
        return dense.get_loss()
    finally:
        pred['hm'], heat[0] = original
