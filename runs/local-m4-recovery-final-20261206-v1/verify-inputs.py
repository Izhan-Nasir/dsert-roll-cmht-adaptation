"""Record input, checkpoint and installed evaluator identities."""
from hashlib import sha256
import json
from pathlib import Path
import sys
import sysconfig

ROOT = Path.home() / 'dsert-build'
M3 = ROOT / 'private-M3-sealed-v1-W6eREP'
ADAPTED = ROOT / 'private-M4-heldout-20261206-v1'
TRAIN = ROOT / 'private-M4-production-20261206-v1'


def digest(path):
    result = sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def read(path):
    return json.loads(path.read_text())


def main():
    seal_path = ADAPTED / 'prediction-seal.json'
    seal = read(seal_path)
    assert digest(seal_path) == 'e2cccce3046584fa277084aa069f6924bfd2ded1957d7e1273e6712e43a9f1d3'
    contract = digest(M3 / 'contract/scoring-contract-v1.json')
    assert contract == '8b2d0cddeb5e07bda8ba25588820f89d2c4dc638354e699dddd799248a7fa488'
    checkpoints = {}
    receipt_hashes = {}
    for path in sorted(TRAIN.glob('*/fresh-restore/complete.json')):
        job = path.parent.parent
        proof = read(path)
        assert proof['status'] == 'PASS'
        assert [row['update'] for row in proof['restorations']] == [64,128,192,256]
        receipt_hashes[job.name] = digest(path)
        checkpoints[job.name] = {}
        for row in proof['restorations']:
            actual = digest(job / ('update-%04d.pt' % row['update']))
            assert actual == row['sha256']
            checkpoints[job.name][str(row['update'])] = actual
    assert len(checkpoints) == seal['complete_models'] == 8
    frames = 0
    for shard, expected in seal['shards'].items():
        proof = ADAPTED / shard / 'complete.json'
        assert digest(proof) == expected
        entry = read(proof)
        fit = shard.split('/')[0]
        assert entry['checkpoint_sha256'] == checkpoints[fit]['256']
        frames += len(entry['original_ids'])
    assert frames == seal['predictions'] == 17992
    site = Path(sysconfig.get_path('platlib')) / 'waymo_open_dataset'
    evaluator = [site / 'metrics/ops' / name for name in ('py_metrics_ops.py', 'metrics_ops.so')]
    evaluator += list((site / 'metrics').glob('*.so'))
    output = dict(predictions_sha256=digest(seal_path), contract_sha256=contract,
                  m3_manifest_sha256=digest(M3 / 'SHA256SUMS'),
                  m3_record_sha256=digest(M3 / 'M3-record.json'),
                  restoration_receipts_sha256=receipt_hashes, checkpoints_sha256=checkpoints,
                  evaluator_sha256={str(p.relative_to(site)): digest(p) for p in sorted(evaluator)})
    Path(sys.argv[1]).write_text(json.dumps(output, indent=2, sort_keys=True) + '\n')


if __name__ == '__main__':
    main()
