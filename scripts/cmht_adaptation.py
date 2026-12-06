"""Configure the approved A3/A4 parameter updates in the restored DSERT model."""
import torch
from torch import nn
from torch.nn.utils import parametrize


class RankFourUpdate(nn.Module):
    def __init__(self, weight):
        super().__init__()
        rows, cols = weight.shape[:2]
        self.left = nn.Parameter(weight.new_zeros(rows, 4))
        self.right = nn.Parameter(weight.new_empty(4, cols))
        nn.init.kaiming_uniform_(self.right, a=5 ** 0.5)

    def forward(self, weight):
        return weight + torch.mm(self.left, self.right).view_as(weight)


def configure(model, method):
    if method not in ("A3", "A4"):
        raise ValueError("Expected A3 or A4")
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    roi = model.lidar.roi_head
    attention = roi.crossattention_head.fuse_blocks
    targets = []
    for projection in ("value_proj", "output_proj"):
        choices = [module for name, module in attention.named_modules()
                   if name.split(".")[-1] == projection and isinstance(module, nn.Linear)]
        if len(choices) != 1 or tuple(choices[0].weight.shape) != (64, 64):
            raise ValueError("Unexpected active ROI attention projection: " + projection)
        targets.append(choices[0])
    convolutions = [module for module in roi.shared_fc_layer if isinstance(module, nn.Conv1d)]
    if len(convolutions) < 2 or tuple(convolutions[1].weight.shape) != (256, 256, 1):
        raise ValueError("Unexpected second ROI shared convolution")
    targets.append(convolutions[1])
    for layer in targets:
        if method == "A3":
            layer.weight.requires_grad_(True)
        else:
            original = layer.weight.detach().clone()
            parametrize.register_parametrization(layer, "weight", RankFourUpdate(layer.weight))
            if not torch.equal(original, layer.weight.detach()):
                raise ValueError("Low-rank initialization changed the pretrained weights")
    trainable = {name: p for name, p in model.named_parameters() if p.requires_grad}
    if sum(p.numel() for p in trainable.values()) != {"A3": 73728, "A4": 3072}[method]:
        raise ValueError("Unexpected trainable parameter count")
    # Select only the released target-assignment and loss branches. Normalization
    # and dropout in the child modules keep their inference-time behavior.
    model.lidar.training = True
    model.lidar.dense_head.training = True
    roi.training = True
    return trainable
