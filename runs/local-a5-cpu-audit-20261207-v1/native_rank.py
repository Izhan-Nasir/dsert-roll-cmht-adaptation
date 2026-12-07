"""Replay fixed-roster native Waymo PR arrays."""
import json
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'local-m3-20261206-v1'))
import score

out={}
for stage in ('baseline','final'):
    raw=json.loads((Path(sys.argv[1])/(stage+'.json')).read_text())
    gt=[np.array([x['gt'] for x in r['rows']],np.float32).reshape(-1,7) for r in raw]
    pd=[np.array(r['pred'],np.float32).reshape(-1,7) for r in raw]
    def ids(rows):
        return np.repeat(np.arange(len(rows),dtype=np.int64),[len(r) for r in rows])
    y,x=np.concatenate(gt),np.concatenate(pd)
    z=score.py_metrics_ops.detection_metrics(x,np.full(len(x),score.VEHICLE,np.uint8),
         np.concatenate([r['scores'] for r in raw]).astype(np.float32),ids(pd),np.zeros(len(x),bool),
         y,np.full(len(y),score.VEHICLE,np.uint8),ids(gt),np.ones(len(y),np.uint8),score.CONFIG)
    out[stage]=dict(ap=float(z[0].numpy()[score.LEVEL])*100,
                    native_pr=z[2].numpy()[score.LEVEL].tolist())
Path(sys.argv[2]).write_text(json.dumps(out,indent=2)+'\n')
