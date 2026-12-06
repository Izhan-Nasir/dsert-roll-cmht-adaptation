"""Bounded native runtime sample and frozen bootstrap block construction."""
from collections import defaultdict
import json
from pathlib import Path
from time import perf_counter
from score import ap, collect, DRIVES, SOURCE, HERE
from bulk_io import load, put_json, require
import numpy as np

ROOT=Path.home()/'dsert-build'
GEOM=ROOT/'private-cmht-geometry-20261206-v1'
INDEX=ROOT/'private-cmht-index-20261206-v1'


def units(data,width):
    out={}
    for drive in DRIVES:
        rows=data[drive]
        if drive=='dusk_clear_0':
            ticks=np.fromstring((GEOM/drive/'raw/lidar/timestamp.txt').read_text(),dtype=np.int64,sep=' ')
            ids=np.arange(len(ticks))
            segments=np.cumsum(np.r_[0,np.diff(ticks)>200])
        else:
            ids=sorted(int(Path(m['name']).stem) for m in load(INDEX/(drive+'.json'))['members']
                       if '/lidar/' in m['name'] and m['name'].endswith('.pcd'))
            segments=np.cumsum(np.r_[0,np.diff(ids)!=1])
        segment=dict(zip(ids,segments))
        partitions=defaultdict(list)
        for row in rows:
            partitions[segment[row[1]]].append(row)
        out[drive]=[items[i:i+width] for items in partitions.values() for i in range(0,len(items),width)]
        require(sum(map(len,out[drive]))==len(rows),'Bootstrap roster changed')
    return out


def drawn(blocks,rng):
    indices=rng.randint(0,len(blocks),size=len(blocks))
    return [row for index in indices for row in blocks[index]]


def source_draw(data,rng):
    source=sorted({row[0] for row in data['S5']})
    refs={name:{s:[r for r in data[name] if r[0]==s] for s in source} for name in SOURCE}
    sampled=rng.choice(source,len(source),replace=True)
    return {name:[row for k in sampled for row in refs[name][k]] for name in SOURCE}


def sample():
    begin=perf_counter()
    data=collect()
    loaded=perf_counter()-begin
    rng=np.random.RandomState(2026)
    inventories={width:units(data,width) for width in (50,100,200)}
    timings=[]
    for _ in range(3):
        group=source_draw(data,rng)
        for name in SOURCE:
            started=perf_counter()
            ap(group[name])
            timings.append(dict(name=name,width=None,seconds=perf_counter()-started))
        for width in (50,100,200):
            for drive in DRIVES:
                selected=drawn(inventories[width][drive],rng)
                started=perf_counter()
                ap(selected)
                timings.append(dict(name=drive,width=width,seconds=perf_counter()-started))
    estimates=sum(row['seconds'] for row in timings)*1000/3
    put_json(HERE/'bootstrap-timing.json',dict(calls=len(timings),samples=timings,preparation_seconds=loaded,
             replicate_count=1000,seed=2026,estimated_evaluation_seconds=estimates,
             proposed_ceiling_seconds=int(np.ceil((estimates*1.5+loaded+60)/60)*60),
             block_counts={width:{name:len(group) for name,group in groups.items()}
                           for width,groups in inventories.items()}))


if __name__=='__main__':
    sample()
