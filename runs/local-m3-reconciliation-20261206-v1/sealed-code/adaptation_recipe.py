"""Future A3/A4 parameter preparation, with no training executable."""
import torch
from torch import nn
from torch.nn.utils import parametrize

PATHS=(
    'lidar.roi_head.crossattention_head.fuse_blocks.self_attn.value_proj',
    'lidar.roi_head.crossattention_head.fuse_blocks.self_attn.output_proj',
    'lidar.roi_head.shared_fc_layer.4',
)
DRIVES=('dusk_clear_0','night_rain_0','night_rain_1','night_rain_2')
FOLDS={held:tuple(d for d in DRIVES if d!=held) for held in DRIVES}
UPDATES=256
ACCUMULATION=4
LR=0.0001
SEED=2026


class AddRankFour(nn.Module):
    def __init__(self,weight):
        super().__init__()
        self.shape=weight.shape
        rows=weight.shape[0]
        cols=weight.numel()//rows
        self.input_factor=nn.Parameter(weight.new_empty((4,cols)))
        nn.init.kaiming_uniform_(self.input_factor,a=5**.5)
        self.output_factor=nn.Parameter(weight.new_zeros((rows,4)))

    def forward(self,weight):
        return weight+(self.output_factor @ self.input_factor).reshape(self.shape)


def prepare_parameters(model,method):
    """Call only after loading a fresh, separately verified fold checkpoint."""
    if method not in ('A3','A4'):
        raise ValueError('Expected A3 or A4')
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    expected=(64,64,256)
    for path,size in zip(PATHS,expected):
        module=model
        for part in path.split('.'):
            module=getattr(module,part)
        shape=module.weight.shape
        if shape[:2]!=(size,size) or module.weight.numel()!=size**2:
            raise ValueError('Pinned projection shape differs: '+path)
        if method=='A3':
            module.weight.requires_grad_(True)
        else:
            parametrize.register_parametrization(module,'weight',AddRankFour(module.weight))
    parameters=[p for p in model.parameters() if p.requires_grad]
    if sum(p.numel() for p in parameters)!=({'A3':73728,'A4':3072}[method]):
        raise ValueError('Unexpected adaptation parameter count')
    return parameters
