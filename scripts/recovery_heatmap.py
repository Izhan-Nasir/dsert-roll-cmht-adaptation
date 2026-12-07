"""Configure the proposal-head recovery candidate in a restored DSERT detector."""
from torch import nn


def configure_heatmap(model):
    path = "lidar.dense_head.heads_list.0.hm.1"
    layer = dict(model.named_modules()).get(path)
    if not isinstance(layer, nn.Conv2d) or layer.bias is None:
        raise ValueError("Expected the checkpoint's final heatmap convolution at " + path)
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)
    layer.weight.requires_grad_(True)
    layer.bias.requires_grad_(True)
    active = {name: p for name, p in model.named_parameters() if p.requires_grad}
    if set(active) != {path + ".weight", path + ".bias"}:
        raise ValueError("Unexpected trainable parameters for heatmap adaptation")
    # Enable target assignment and training losses without enabling dropout
    # or running-statistic updates in their child modules.
    model.lidar.training = True
    model.lidar.dense_head.training = True
    model.lidar.roi_head.training = True
    return active
