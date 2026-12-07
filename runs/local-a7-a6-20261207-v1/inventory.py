"""Verify planned A6 hook paths against a CPU-loaded pinned checkpoint."""
import json
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'local-a5-cpu-audit-20261207-v1'))
from cpu_audit import prepare_model,audit,HELD

folds,roster=audit()
output=Path(sys.argv[1]).resolve()
private=Path(sys.argv[2]).resolve()
private.mkdir(mode=0o700)
model,_,_=prepare_model(private,roster,next(f for f in folds if f['holdout']==HELD))
paths=('lidar.vfe','lidar.backbone3d.conv1','lidar.backbone3d.conv2',
       'lidar.backbone3d.conv3','lidar.backbone3d.conv4','lidar.backbone3d.conv_out',
       'lidar.map_to_bev','lidar.backbone2d','lidar.backbone2d_radar.fusion',
       'lidar.lidar_radar_union','lidar.dense_head','lidar.dense_head.shared_conv')
inventory={}
for name in paths:
    m=model.get_submodule(name)
    inventory[name]=dict(type=type(m).__name__,parameters=sum(p.numel() for p in m.parameters()))
grid=model.lidar.backbone3d.sparse_shape
output.write_text(json.dumps(dict(total=sum(p.numel() for p in model.parameters()),hooks=inventory,
                        sparse_grid=list(map(int,grid))),indent=2)+'\n')
