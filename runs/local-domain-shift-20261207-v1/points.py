"""Deterministic 48-frame, pre-sentinel point-cloud sample."""
import hashlib
import json
from pathlib import Path
import sys
from collections import Counter
import numpy as np
from scipy.spatial.transform import Rotation

ROOT=Path.home()/'dsert-build'
BULK=ROOT/'private-bulk-acquisition-20261206-v1'
SOURCE=ROOT/'private-M3-sealed-v1-W6eREP/inputs/scoring-inputs.json'
DRIVES=('dusk_clear_0','night_rain_1','night_rain_2')
LOW=np.array([0,-76.8,-2.])
HIGH=np.array([76.8,76.8,4.])
VOXEL=np.array([.2,.2,.15])


def read(p):
    return json.loads(p.read_text())


def q(a):
    return np.percentile(a,[0,5,25,50,75,95,100]).tolist() if len(a) else []


def locate():
    result={'source':[]}
    frozen=read(SOURCE)['modes']
    for shard in (BULK/'shard-01',BULK/'shard-02'):
        for sequence,frames in read(shard/'frame-ids.json').items():
            result['source'].extend((sequence,i,shard) for i in frames)
    for drive in DRIVES:
        result[drive]=[]
        for shard in sorted(BULK.glob('shard-*')):
            if not (shard/'processed_data'/drive).is_dir():
                continue
            result[drive].extend((drive,i,shard) for i in read(shard/'frame-ids.json')['eligible'])
    picked={}
    for mode,entries in result.items():
        entries.sort()
        picked[mode]=[entries[(2*i+1)*len(entries)//24] for i in range(12)]
    return picked,frozen


def main(destination):
    roster,frozen=locate()
    output={}
    for mode,entries in roster.items():
        results=[]
        for seq,i,shard in entries:
            rel='processed_data/{}/LIDAR_LIVOX_Tilted/{:04d}.npy'.format(seq,i)
            path=shard/rel
            if not path.is_file():
                # Source conversion keeps source-local sample index names.
                choices={p.stem:p for p in (shard/'processed_data'/seq/'LIDAR_LIVOX_Tilted').glob('*.npy')}
                ids=read(shard/'frame-ids.json')[seq]
                assert len(choices)==len(ids)
                path=choices[sorted(choices)[ids.index(i)]]
                rel=str(path.relative_to(shard))
            expected=read(shard/'complete.json')['files'][rel]
            assert hashlib.sha256(path.read_bytes()).hexdigest()==expected['sha256']
            a=np.load(str(path),allow_pickle=False)
            pts=np.column_stack([a[k] for k in ('x','y','z')])
            keep=((pts>=LOW)&(pts<HIGH)).all(axis=1)
            cell=np.floor((pts[keep]-LOW)/VOXEL).astype(int)
            voxels,count=np.unique(cell,axis=0,return_counts=True)
            bev=np.unique(voxels[:,:2],axis=0)
            angles=np.arctan2(pts[:,1],pts[:,0])
            radial=np.linalg.norm(pts[:,:2],axis=1)
            near=(radial>=5)&(radial<=15)&(np.abs(angles)<.35)
            floor=float(np.percentile(pts[near,2],10)) if near.any() else None
            record=frozen['S5' if mode=='source' else 'CMHT']['{}/{}'.format(seq,i)]
            objects=[]
            with np.load(record['path'],allow_pickle=False) as gt:
                mask=gt['gt_names']=='Vehicle'
                for box,native,rotation in zip(gt['gt_boxes'][mask],gt['gt_lidar_points'][mask],gt['gt_roll_pitch_yaw'][mask]):
                    d=pts-box[:3]
                    # SciPy extrinsic xyz is Rz @ Ry @ Rx.
                    local=Rotation.from_euler('xyz',rotation).inv().apply(d.astype(float))
                    n=int((np.abs(local)<=box[3:6]/2+1e-6).all(axis=1).sum())
                    objects.append(dict(distance=float(np.linalg.norm(box[:2])),volume=float(np.prod(box[3:6])),
                                        count=n,density=n/float(np.prod(box[3:6])),sealed_count=int(native)))
            results.append(dict(sequence=seq,frame=i,sha256=expected['sha256'],bytes=path.stat().st_size,
              points=len(a),clipped_points=int(keep.sum()),occupied_voxels=len(voxels),bev_cells=len(bev),
              mean_points_per_voxel=float(count.mean()),vertical=q(pts[:,2]),horizontal_range=q(radial),
              azimuth_bin_counts=np.histogram(angles,bins=np.linspace(-np.pi,np.pi,37))[0].tolist(),
              intensity=q(a['intensity']),near_ground_proxy=floor,
              relative_z=q(pts[:,2]-floor) if floor is not None else [],objects=objects))
        output[mode]=results
    Path(destination).write_text(json.dumps(output,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main(sys.argv[1])
