"""Private content-verified checkpoints at optimizer update boundaries."""
import os
from pathlib import Path
import random
import tempfile

import numpy as np
import torch

from folds import digest


def rng_state(cuda):
    return dict(python=random.getstate(),numpy=np.random.get_state(),torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if cuda else None)


def save_chunk(path,model,optimizer,update,identity,cuda=True,measurements=None):
    if update<1 or update>256:
        raise ValueError('Invalid update boundary')
    path=Path(path)
    path.parent.mkdir(mode=0o700,parents=True,exist_ok=True)
    current={n:p.detach().cpu().clone() for n,p in model.named_parameters() if p.requires_grad}
    data=dict(identity=identity,update=update,next_exposure=4*update,parameters=current,
              optimizer=optimizer.state_dict(),rng=rng_state(cuda),measurements=measurements)
    with tempfile.TemporaryDirectory(dir=str(path.parent)) as tmp:
        stage=Path(tmp)/'checkpoint.pt'
        with stage.open('wb') as out:
            torch.save(data,out)
            out.flush()
            os.fsync(out.fileno())
        sha=digest(stage)
        side=Path(tmp)/'checkpoint.sha256'
        side.write_text(sha+'\n')
        stage.chmod(0o400)
        side.chmod(0o400)
        os.link(str(stage),str(path))
        os.link(str(side),str(path)+'.sha256')
    return sha


def restore_chunk(path,model,optimizer,identity,cuda=True):
    path=Path(path)
    if digest(path)!=Path(str(path)+'.sha256').read_text().strip():
        raise ValueError('Checkpoint digest mismatch')
    state=torch.load(str(path),map_location='cpu')
    if state['identity']!=identity or state['next_exposure']!=4*state['update']:
        raise ValueError('Checkpoint fold, run identity or schedule differs')
    selected={n:p for n,p in model.named_parameters() if p.requires_grad}
    if selected.keys()!=state['parameters'].keys():
        raise ValueError('Trainable parameter roster differs')
    with torch.no_grad():
        for name,p in selected.items():
            saved=state['parameters'][name]
            if p.shape!=saved.shape or p.dtype!=saved.dtype:
                raise ValueError('Checkpoint parameter metadata differs')
            p.copy_(saved)
    optimizer.load_state_dict(state['optimizer'])
    rng=state['rng']
    random.setstate(rng['python'])
    np.random.set_state(rng['numpy'])
    torch.set_rng_state(rng['torch'])
    if cuda:
        torch.cuda.set_rng_state_all(rng['cuda'])
    return state['update']
