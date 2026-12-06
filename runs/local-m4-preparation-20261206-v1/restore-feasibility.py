"""Fresh-process verification of the real chunk, without a detector forward."""
import os
from pathlib import Path
import sys

import torch
from checkpointing import restore_chunk
from feasibility import frozen, recipe, smoke
from folds import INPUT, digest, load
from overlays.dsert import build, Interventions

root=Path(sys.argv[1]).resolve()
metadata=load(root/'result.json')
identity=metadata['identity']
first=identity['schedule'][0]
if first['drive']==identity['holdout']:
    raise ValueError('Restore setup points to held-out shard')
source=Path(os.environ['DETECTOR_SOURCE'])
os.chdir(str(source/'detection/tools'))
smoke.cfg_from_yaml_file(smoke.CONFIG,smoke.cfg)
assert digest(Path(smoke.CONFIG))==identity['config_sha256']
assert digest(Path(smoke.cfg.DATA_CONFIG['_BASE_CONFIG_']))==identity['base_config_sha256']
smoke.cfg.ROOT_DIR=source/'detection'
smoke.cfg.TAG=Path(smoke.CONFIG).stem
smoke.cfg.EXP_GROUP_PATH='det_model_cfgs/dsert'
shard=INPUT/('shard-%02d'%first['shard'])
assert digest(shard/'complete.json')==first['input_receipt_sha256']
ds=smoke.DSERTTrainingDataset(smoke.cfg.DATA_CONFIG,smoke.cfg.CLASS_NAMES,str(shard),training=False,
                             logger=smoke.common_utils.create_logger(rank=0))
assert {r['sequence_name'] for r in ds.infos}=={first['drive']}
flags=Interventions(True,first['drive']!='dusk_clear_0')
model=build(smoke.cfg.MODEL,len(smoke.cfg.CLASS_NAMES),ds,flags)
work=root/'restore'
work.mkdir(mode=0o700)
smoke.coverage(model,Path.home()/'dsert-build/private-source-smoke-20261206-v1/checkpoint_epoch_20.pth',work)
model.cuda().eval()
parameters=recipe.prepare_parameters(model,identity['method'])
optimizer=torch.optim.AdamW(parameters,lr=recipe.LR,weight_decay=0)
assert frozen(model)==identity['frozen_digest']
path=root/'update-0001.pt'
assert restore_chunk(path,model,optimizer,identity)==1
wanted=torch.load(str(path),map_location='cpu')
for name,p in model.named_parameters():
    if p.requires_grad:
        assert torch.equal(p.cpu(),wanted['parameters'][name])
assert all(float(s['step'])==1 for s in optimizer.state.values())
assert torch.equal(torch.get_rng_state(),wanted['rng']['torch'])
assert all(torch.equal(a,b) for a,b in zip(torch.cuda.get_rng_state_all(),wanted['rng']['cuda']))
assert frozen(model)==identity['frozen_digest']
smoke.write_receipt(work/'verification.json',dict(status='PASS',optimizer_steps=1,next_exposure=4,
    selected_parameters=sum(p.numel() for p in parameters),chunk_sha256=digest(path),forward_calls=0))
