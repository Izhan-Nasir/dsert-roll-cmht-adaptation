"""Configure the proposal-head recovery candidate in a restored DSERT detector."""
from torch import nn


def configure_heatmap(model, geometry=False):
    outputs = {"hm": 3}
    if geometry:
        outputs.update(center=2, center_z=1)
    modules = dict(model.named_modules())
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)
    expected = set()
    for name, channels in outputs.items():
        path = "lidar.dense_head.heads_list.0." + name + ".1"
        layer = modules.get(path)
        if (not isinstance(layer, nn.Conv2d) or layer.bias is None or
                tuple(layer.weight.shape) != (channels, 64, 3, 3) or layer.bias.numel() != channels):
            raise ValueError("Unexpected checkpoint output layer: " + path)
        layer.weight.requires_grad_(True)
        layer.bias.requires_grad_(True)
        expected.update((path + ".weight", path + ".bias"))
    active = {name: p for name, p in model.named_parameters() if p.requires_grad}
    if set(active) != expected:
        raise ValueError("Unexpected trainable proposal parameters")
    # Enable target assignment and training losses without enabling dropout
    # or running-statistic updates in their child modules.
    model.lidar.training = True
    model.lidar.dense_head.training = True
    model.lidar.roi_head.training = True
    return active
