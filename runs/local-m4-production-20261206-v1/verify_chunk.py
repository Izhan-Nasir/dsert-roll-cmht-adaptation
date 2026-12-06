"""Independent CPU verification of a saved training chunk."""
import hashlib
import json
from pathlib import Path
import sys
import torch

path,identity_path,out=map(Path,sys.argv[1:])
def hash_file(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()
sha=hash_file(path)
assert sha==Path(str(path)+'.sha256').read_text().strip()
chunk=torch.load(str(path),map_location='cpu')
assert chunk['identity']==json.loads(identity_path.read_text())
step=chunk['update']
assert step in (64,128,192,256) and chunk['next_exposure']==4*step
assert chunk['measurements']['loss_receipt_sha256']==hash_file(path.parent/('updates-%04d.jsonl'%step))
assert sum(p.numel() for p in chunk['parameters'].values())==chunk['identity']['selected_parameters']
assert all(torch.isfinite(p).all() and p.dtype==torch.float32 for p in chunk['parameters'].values())
assert all(float(row['step'])==step for row in chunk['optimizer']['state'].values())
assert all(torch.isfinite(row[key]).all() for row in chunk['optimizer']['state'].values()
           for key in ('exp_avg','exp_avg_sq'))
assert chunk['rng']['cuda'] and len(chunk['identity']['schedule'])==1024
with out.open('x') as file:
    json.dump(dict(sha256=sha,update=step,cpu_process_verified=True),file)
