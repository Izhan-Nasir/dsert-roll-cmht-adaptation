"""CPU verification of all fixed final checkpoints before held-out execution."""
import json
from pathlib import Path
import sys
import torch

root=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(root/'runs/local-m4-preparation-20261206-v1'))
from folds import audit,digest,schedule,load,BUILD,CONTRACT_SHA
from importlib.util import spec_from_file_location,module_from_spec

spec=spec_from_file_location('recipe',str(root/'runs/local-m3-20261206-v1/adaptation_recipe.py'))
recipe=module_from_spec(spec)
spec.loader.exec_module(recipe)
weights=BUILD/'private-source-smoke-20261206-v1/checkpoint_epoch_20.pth'
original=digest(weights)
assert original=='0f248b0affdc0ff09333bd7c4cc751a2535299abb7491e8acd6340851d7dc034'
folds,groups=audit()
production=BUILD/'private-M4-production-20261206-v1'
results={}
for method in ('A3','A4'):
    for held in groups:
        folder=production/(method+'-'+held)
        identity=load(folder/'identity.json')
        proof=load(folder/'fresh-restore/complete.json')
        path=folder/'update-0256.pt'
        sha=digest(path)
        assert load(folder/'verified-0256.json')['sha256']==sha
        assert proof['status']=='PASS' and proof['optimizer_updates']==256
        assert dict(update=256,sha256=sha) in proof['restorations']
        assert identity['checkpoint_sha256']==original and identity['contract']==CONTRACT_SHA
        assert identity['holdout']==held and identity['method']==method
        assert identity['schedule']==schedule(folds,groups,held)
        assert proof['frozen_digest']==identity['frozen_digest']
        data=torch.load(str(path),map_location='cpu')
        assert data['update']==256 and data['identity']==identity
        suffix=('.weight',) if method=='A3' else ('.parametrizations.weight.0.input_factor',
                                                 '.parametrizations.weight.0.output_factor')
        names={base+s for base in recipe.PATHS for s in suffix}
        assert names==set(data['parameters'])
        size=sum(x.numel() for x in data['parameters'].values())
        assert size==(73728 if method=='A3' else 3072)
        assert all(x.dtype==torch.float32 and torch.isfinite(x).all() for x in data['parameters'].values())
        results[folder.name]=dict(checkpoint_sha256=sha,heldout_frames=len(groups[held]),
                                  parameters=size,names=sorted(names),frozen_digest=proof['frozen_digest'])
print(json.dumps(results,indent=2,sort_keys=True))
