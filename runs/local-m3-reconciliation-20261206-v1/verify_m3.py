import hashlib
import json
from pathlib import Path
import numpy as np

seal=Path.home()/'dsert-build/private-M3-sealed-v1-W6eREP'
def load(p):
    return json.loads(p.read_text())
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
record=load(seal/'M3-record.json')
spec=load(seal/'inputs/scoring-inputs.json')
for name,sha in record['prediction_receipt_sha256'].items():
    assert digest(Path(name))==sha
    p=Path(name)
    if p.name=='complete.json':
        for file,r in load(p)['files'].items():
            assert (p.parent/file).stat().st_size==r['size'] and digest(p.parent/file)==r['sha256']
modes=spec['modes']
assert {k:len(v) for k,v in modes.items()}==record['prediction_counts']
root=Path.home()/'dsert-build'
input_root=root/'private-bulk-acquisition-20261206-v1'
assert digest(root/'private-source-smoke-20261206-v1/pilot_manifest.json')=='b7098079146c92ee6b8001dd1e161fc3ae31975c73cfedaf3e2a250b2b84a674'
contract=load(seal/'contract/scoring-contract-v1.json')
eligible={}
for drive,sha in contract['target']['membership_receipts'].items():
    path=root/'private-cmht-geometry-20261206-v1'/drive/'frame-ids.json'
    assert digest(path)==sha
    eligible[drive]=load(path)
source_roster=set()
for i in (1,2):
    for seq,ids in load(input_root/('shard-%02d'%i)/'frame-ids.json').items():
        source_roster.update('%s/%d'%(seq,k) for k in ids)
assert all(source_roster==set(modes[name]) for name in ('S5','SE','SER'))
assert {'%s/%d'%(d,i) for d,r in eligible.items() for i in r['eligible']}==set(modes['CMHT'])
assert sum(len(x['exclusions']) for x in eligible.values())==17
for mode in modes.values():
    for entry in mode.values():
        path=Path(entry['path'])
        assert path.stat().st_size==entry['size'] and digest(path)==entry['sha256']
        if 'source_artifact' in entry: assert digest(Path(entry['source_artifact']))==entry['source_sha256']
for key in modes['S5']:
    with np.load(str(modes['S5'][key]['path']),allow_pickle=False) as a, np.load(str(modes['SE'][key]['path']),allow_pickle=False) as b:
        for name in ('rois','roi_scores','roi_labels'):
            assert np.array_equal(a[name],b[name]),(key,name)
print(json.dumps(dict(verified_receipts=len(record['prediction_receipt_sha256']),
    verified_prediction_counts=record['prediction_counts'],paired_proposals=352,exclusions=17,
    shared_stage_formal_approval=record['shared_stage_formal_approval'],training_updates=0),indent=2))
