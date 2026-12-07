"""Fresh offline verification of M3, M4 and recovery identities."""
from collections import Counter
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path[:0] = [str(REPO/'runs'/p) for p in ('local-m4-preparation-20261206-v1','local-bulk-acquisition-20261206-v1')]
from folds import audit, digest, schedule
from bulk_io import load, verify_file
ROOT = Path.home()/'dsert-build'
M3 = ROOT/'private-M3-sealed-v1-W6eREP'
REC = ROOT/'private-M4-recovery-seal-20261206-v1'
ADAPTED = ROOT/'private-M4-heldout-20261206-v1'
TRAIN = ROOT/'private-M4-production-20261206-v1'


def main(destination):
    for folder in (M3, REC):
        subprocess.check_call(['sha256sum','-c','SHA256SUMS'], cwd=str(folder))
    summary = subprocess.check_output(['git','rev-parse','HEAD'], cwd=str(ROOT/'detector-v2-source')).decode().strip()
    assert summary == '158d3e1dce94ce804405ffbc2291351231431541'
    contract = load(M3/'contract/scoring-contract-v1.json')
    pretrained = digest(ROOT/'private-source-smoke-20261206-v1/checkpoint_epoch_20.pth')
    assert pretrained == contract['checkpoint_sha256']
    identity = load(REC/'input-identities.json')
    assert digest(M3/'SHA256SUMS') == identity['m3_manifest_sha256']
    assert digest(ADAPTED/'prediction-seal.json') == identity['predictions_sha256']
    folds, roster = audit()
    inputs = load(M3/'inputs/scoring-inputs.json')['modes']
    for stage, items in inputs.items():
        for item in items.values():
            verify_file(Path(item['path']), item)
            if 'source_artifact' in item:
                assert digest(Path(item['source_artifact'])) == item['source_sha256']
    assert {m:len(items) for m,items in inputs.items()} == {'CMHT':8996,'S5':352,'SE':352,'SER':352}
    assert set(inputs['S5']) == set(inputs['SE']) == set(inputs['SER'])
    assert set(inputs['CMHT']) == {'{}/{}'.format(d,i) for d,ids in roster.items() for i in ids}
    for fit, checkpoints in identity['checkpoints_sha256'].items():
        result = load(TRAIN/fit/'fresh-restore/complete.json')
        method, held = fit.split('-',1)
        planned = schedule(folds, roster, held)
        assert len(planned) == result['exposures'] == 1024
        assert all(r['drive'] != held for r in planned)
        assert digest(TRAIN/fit/'fresh-restore/complete.json') == identity['restoration_receipts_sha256'][fit]
        for step, sha in checkpoints.items():
            assert digest(TRAIN/fit/('update-%04d.pt'%int(step))) == sha
    assert sum(map(len,identity['checkpoints_sha256'].values())) == 32
    seal = load(ADAPTED/'prediction-seal.json')
    misses = Counter()
    seen = {'A3':set(),'A4':set()}
    for name, sha in seal['shards'].items():
        directory = ADAPTED/name
        method,drive = name.split('/')[0].split('-',1)
        proof = load(directory/'complete.json')
        assert digest(directory/'complete.json') == sha
        assert proof['checkpoint_sha256'] == identity['checkpoints_sha256'][method+'-'+drive]['256']
        journal = load(directory/'frames.json')
        assert set(map(int,journal)) == set(proof['original_ids'])
        for number,row in journal.items():
            key = '{}/{}'.format(drive,number)
            assert key not in seen[method]
            seen[method].add(key)
            assert row['adaptation_checkpoint_sha256'] == proof['checkpoint_sha256']
            assert row['input_receipt_sha256'] == roster[drive][int(number)][1]
            verify_file(directory/row['artifact'],row)
    assert all(s == set(inputs['CMHT']) for s in seen.values())
    audit_proposals = load(REPO/'runs/local-m4-recovery-timing-20261206-v1/proposal-audit.json')
    for fit,x in audit_proposals['models'].items():
        misses[fit.split('-',1)[0]] += x['failed_frames']
    assert misses == {'A3':326,'A4':356}
    results = load(REC/'report/results.json')
    row = results['primary'][-1]
    vals = [row[k] for k in ('S5','Frozen','degradation','A3_ap','A4_ap','A3_recovery','A4_recovery','A3_ratio','A4_ratio','difference')]
    vals += row['difference_ci']['interval'] + [results['primary'][1]['A3_recovery']]
    assert [round(x,3) for x in vals] == [86.918,59.134,27.783,57.726,58.351,-1.408,-.783,-5.068,-2.819,-.625,-1.414,.151,3.040]
    assert [results['costs'][m]['parameters'] for m in ('A3','A4')] == [73728,3072]
    output = dict(status='PASS', detector_revision=summary, pretrained_sha256=pretrained,
                  m3_manifest_sha256=digest(M3/'SHA256SUMS'), recovery_manifest_sha256=digest(REC/'SHA256SUMS'),
                  adapted_seal_sha256=identity['predictions_sha256'], training_receipts=identity['restoration_receipts_sha256'],
                  target_manifest_hashes=contract['target']['membership_receipts'],
                  shard_receipt_hashes=sorted({value[1] for ids in roster.values() for value in ids.values()}),
                  folds=folds, exclusions=17, frozen_predictions=sum(map(len,inputs.values())),
                  adapted_predictions=sum(map(len,seen.values())), checkpoints=32,
                  strict_misses=dict(misses), reconciled_values=vals)
    destination.write_text(json.dumps(output,indent=2,sort_keys=True)+'\n')


if __name__ == '__main__':
    main(Path(sys.argv[1]))
