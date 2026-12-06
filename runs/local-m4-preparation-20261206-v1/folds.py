"""Frozen CMHT fold index and deterministic paired sampler."""
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import random

REPO=Path(__file__).resolve().parents[2]
BUILD=Path.home()/'dsert-build'
INPUT=BUILD/'private-bulk-acquisition-20261206-v1'
CONTRACT=REPO/'runs/local-bulk-acquisition-20261206-v1/scoring-contract-v1.json'
CONTRACT_SHA='8b2d0cddeb5e07bda8ba25588820f89d2c4dc638354e699dddd799248a7fa488'
GEOM=BUILD/'private-cmht-geometry-20261206-v1'


def load(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open('rb') as file:
        out=sha256()
        for block in iter(lambda:file.read(1048576),b''):
            out.update(block)
    return out.hexdigest()


def audit():
    if digest(CONTRACT)!=CONTRACT_SHA:
        raise ValueError('Scoring contract differs')
    config=load(CONTRACT)
    plan=load(REPO/'runs/local-source-annotation-contract-20261206-v1/bulk-budget.json')
    identity={}
    grouped=defaultdict(dict)
    for shard in plan['shards']:
        if shard['dataset']!='target':
            continue
        drive=shard['drive']
        number=shard['shard']
        root=INPUT/('shard-%02d'%number)
        seal=load(root/'complete.json')
        roster=load(root/'frame-ids.json')
        receipt_hash=digest(root/'complete.json')
        if seal['plan_sha256']!=shard['plan_sha256'] or (root/'complete.json').stat().st_mode&0o222:
            raise ValueError('Input shard receipt differs')
        if len(roster['eligible'])!=shard['frames']:
            raise ValueError('Shard frame count differs')
        for i in roster['eligible']:
            if i in grouped[drive]:
                raise ValueError('Duplicate frame in '+drive)
            stem='{:04d}'.format(i)
            for sensor,folder,ext in [('lidar','LIDAR_LIVOX_Tilted','.npy'),
                                      ('rgb','rectified_crop_RGB_L','.png'),
                                      ('thermal','rectified_THERMAL_L','.png'),
                                      ('radar','RADAR_Tilted','.npy')]:
                if sensor=='radar' and drive!='dusk_clear_0':
                    continue
                key='processed_data/{}/{}/{}{}'.format(drive,folder,stem,ext)
                file=seal['files'][key]
                # Same-release time evidence exists for dusk only. Across drives
                # use strong file identities for all retained sensor modalities.
                owner=identity.setdefault((sensor,file['sha256']),drive)
                if owner!=drive:
                    raise ValueError('Exact {} content overlap: {} and {}'.format(sensor,owner,drive))
            grouped[drive][i]=(number,receipt_hash)
    excluded=0
    for drive,expected in config['target']['membership_receipts'].items():
        path=GEOM/drive/'frame-ids.json'
        if digest(path)!=expected or set(load(path)['eligible'])!=set(grouped[drive]):
            raise ValueError('Frozen eligible roster differs')
        excluded+=len(load(path)['exclusions'])
    if excluded!=17 or sum(map(len,grouped.values()))!=8996:
        raise ValueError('Target totals differ')
    ticks=list(map(int,(GEOM/'dusk_clear_0/raw/lidar/timestamp.txt').read_text().split()))
    if not all(a<b for a,b in zip(ticks,ticks[1:])):
        raise ValueError('Known timestamp order invalid')
    return config['folds'],dict(grouped)


def schedule(folds,grouped,held,exposures=1024):
    fold=next(f for f in folds if f['holdout']==held)['train']
    if held in fold or len(fold)!=3:
        raise ValueError('Invalid fold')
    rng=random.Random(2026)
    result=[]
    for _ in range(exposures):
        drive=rng.choice(fold)
        frame=rng.choice(sorted(grouped[drive]))
        shard,receipt=grouped[drive][frame]
        result.append(dict(drive=drive,frame=frame,shard=shard,input_receipt_sha256=receipt,
                           roi_seed=rng.randrange(2**32)))
    return result
