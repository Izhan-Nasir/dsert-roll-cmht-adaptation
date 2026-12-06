"""No detector forward, backward or optimizer step."""
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import sys
import tempfile

import torch
from torch import nn
from folds import audit, schedule, REPO, BUILD, digest
from checkpointing import save_chunk, restore_chunk

spec=importlib.util.spec_from_file_location('recipe',str(REPO/'runs/local-m3-20261206-v1/adaptation_recipe.py'))
recipe=importlib.util.module_from_spec(spec)
spec.loader.exec_module(recipe)


def shell():
    model=nn.Module()
    for name,size in zip(recipe.PATHS,(64,64,256)):
        parent=model
        parts=name.split('.')
        for part in parts[:-1]:
            if not hasattr(parent,part):
                parent.add_module(part,nn.Module())
            parent=getattr(parent,part)
        parent.add_module(parts[-1],nn.Conv1d(size,size,1) if size==256 else nn.Linear(size,size))
    return model


weights=BUILD/'private-source-smoke-20261206-v1/checkpoint_epoch_20.pth'
assert digest(weights)=='0f248b0affdc0ff09333bd7c4cc751a2535299abb7491e8acd6340851d7dc034'
actual=torch.load(str(weights),map_location='cpu')['model_state']
assert len(actual)==1320
shapes={name:list(actual[name+'.weight'].shape) for name in recipe.PATHS}
assert [actual[name+'.weight'].numel() for name in recipe.PATHS]==[4096,4096,65536]
del actual
folds,grouped=audit()
records={}
for fold in folds:
    held=fold['holdout']
    rows=schedule(folds,grouped,held)
    assert rows==schedule(folds,grouped,held) and len(rows)==1024
    assert all(r['drive'] in fold['train'] and r['drive']!=held for r in rows)
    records[held]=dict(schedule_sha256=sha256(json.dumps(rows,sort_keys=True).encode()).hexdigest(),
                       exposures=len(rows),counts={d:sum(r['drive']==d for r in rows) for d in fold['train']})
for method in ('A3','A4'):
    model=shell()
    original={name:model.get_submodule(name).weight.detach().clone() for name in recipe.PATHS}
    selected=recipe.prepare_parameters(model,method)
    assert all(torch.equal(w, model.get_submodule(name).weight) for name,w in original.items())
    optimizer=torch.optim.AdamW(selected,lr=recipe.LR,weight_decay=0)
    identity=dict(method=method,fixture='serialization_only')
    with tempfile.TemporaryDirectory() as output:
        saved=Path(output)/'fixture.pt'
        save_chunk(saved,model,optimizer,1,identity,cuda=False)
        fresh=shell()
        runtime=recipe.prepare_parameters(fresh,method)
        second=torch.optim.AdamW(runtime,lr=recipe.LR,weight_decay=0)
        assert restore_chunk(saved,fresh,second,identity,cuda=False)==1
        assert all(torch.equal(a,b) for a,b in zip(selected,runtime))
print(json.dumps(dict(status='PASS',torch=torch.__version__,checkpoint_shapes=shapes,folds=records,
                      overlap='no cross-drive retained sensor hash matches; night timestamps absent',
                      backward=0,optimizer_updates=0),indent=2))
