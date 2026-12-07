"""Original CMHT category and full-orientation checks, development drives only."""
from collections import Counter
from pathlib import Path
import json
import sys
import numpy as np
from scipy.spatial.transform import Rotation

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]/'scripts'))
from convert_cmht_geometry import box_arrays, CLASSES, region_mask
from points import BULK,ROOT,DRIVES,q

def read(path):
    return json.loads(path.read_text())


def main(output):
    report={}
    for drive in DRIVES:
        original=ROOT/'private-cmht-label-audit-v1'/drive
        stats,eligible,extreme=[],[],[]
        names=Counter()
        largest=0.
        for path in sorted(original.glob('*.json')):
            try:
                frame=int(path.stem)
            except ValueError:
                continue
            objects=read(path)
            if not isinstance(objects,list):
                continue
            names.update(o['obj_type'] for o in objects)
            veh=[o for o in objects if CLASSES.get(o['obj_type'])=='Vehicle']
            if not veh:
                continue
            boxes,full,_=box_arrays(veh)
            for i,(o,b) in enumerate(zip(veh,boxes)):
                angles=[o['psr']['rotation'][k] for k in 'xyz']
                rot=Rotation.from_euler('xyz',angles)
                corners=rot.apply(np.array([[x,y,z] for x in (-.5,.5) for y in (-.5,.5) for z in (-.5,.5)])*b[3:6])+b[:3]
                a=np.asarray(sorted(map(tuple,corners.tolist())))
                z=np.asarray(sorted(map(tuple,full[i].tolist())))
                # Comparing pairwise nearest corners avoids a lexicographic tie at roundoff.
                residual=np.linalg.norm(a[:,None,:]-z[None,:,:],axis=2).min(axis=1).max()
                largest=max(largest,float(residual))
                entry=list(b)+list(angles[:2])+[float(corners[:,2].min())]
                stats.append(entry)
                if region_mask(b[None])[0]:
                    eligible.append(entry)
                if b[5]>=4:
                    extreme.append(dict(frame=frame,category=o['obj_type'],height=float(b[5]),
                                        center_z=float(b[2]),full_bottom=float(corners[:,2].min())))
        shard=next(p for p in sorted(BULK.glob('shard-*')) if (p/'processed_data'/drive).is_dir())
        calib={}
        for cam in ('front','ir'):
            raw=read(shard/'raw/calib/camera'/(cam+'.json'))
            E=np.asarray(raw['extrinsic']).reshape(4,4)
            K=np.asarray(raw['intrinsic']).reshape(3,3)
            R=E[:3,:3]
            calib[cam]=dict(rotation_determinant=float(np.linalg.det(R)),
                orthogonality_residual=float(abs(R.T@R-np.eye(3)).max()),
                inverse_residual=float(abs(np.linalg.inv(E)@E-np.eye(4)).max()),
                focal_diagonal=K.diagonal().tolist(),bottom_row=E[-1].tolist())
        columns=('x','y','z','length','width','height','yaw','roll','pitch','full_bottom')
        report[drive]=dict(original_classes=dict(names),verified_label_files=len(list(original.glob('*.json'))),
            all_released_eligible_frame_vehicle=len(stats),scoring_region_vehicle=len(eligible),
            quantiles_all=dict(zip(columns,[q(x) for x in np.asarray(stats).T])),
            quantiles_region=dict(zip(columns,[q(x) for x in np.asarray(eligible).T])),
            extreme_counts=dict(Counter(x['category'] for x in extreme)),
            examples=sorted(extreme,key=lambda x:-x['height'])[:5],
            corner_residual_m=largest, calibration=calib)
    Path(output).write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    main(sys.argv[1])
