"""Read-only, fixed frame-67 source adapter. Hash checks precede deserialization."""
import hashlib, io, json, math, pickle
from pathlib import Path
import numpy as np
SEQUENCE='Clear/2025_04_15_08_25_27'
NAMES={'lidar':'LIDAR_LIVOX_Tilted/0067.npy','radar':'RADAR_Tilted/0067.npy','rgb':'rectified_crop_RGB_L/0067.jpg','thermal':'rectified_THERMAL_L/0067.png','event':'rectified_EVENT_L/0067.npz','label':'label.pkl'}

class SourceScene:
    def __init__(self, root, repo):
        self.root=(root/'sample/processed_data').resolve()
        receipts=json.loads((repo/'runs/local-suppression-verification-20261206-v1/original-inputs-reverified.json').read_text())
        self.hashes={r['path']:r['sha256'] for r in receipts}
    def read(self, sensor):
        if sensor not in NAMES: raise ValueError('Unknown source sensor')
        rel=SEQUENCE+'/'+NAMES[sensor]; p=(self.root/rel).resolve()
        if not p.is_relative_to(self.root): raise ValueError('Source path escaped root')
        b=p.read_bytes()
        if hashlib.sha256(b).hexdigest()!=self.hashes[rel]: raise ValueError('Source artifact digest mismatch')
        return b
    def label(self):
        # Only the exact, previously verified label digest is deserialized, never user input.
        d=pickle.loads(self.read('label')); f=d['info'][67]
        if f['sample_idx']!=67 or f['frame_idx']!='0067' or f['sequence_name']!=SEQUENCE: raise ValueError('Source identity mismatch')
        return d['meta'],f
    def metadata(self):
        m,f=self.label(); sensors={}
        for s in NAMES:
            try:
                b=self.read(s); sensors[s]={'status':'verified','sha256':hashlib.sha256(b).hexdigest(),'bytes':len(b)}
            except FileNotFoundError: sensors[s]={'status':'unavailable'}
            except ValueError: sensors[s]={'status':'invalid'}
        cal=m['calibration']
        cameras={k:{'intrinsic':cal[k]['intrinsic'].tolist(),'lidar_to_camera':cal['Livox'][k].tolist(),'shape_wh':cal[k]['shape'].tolist()} for k in ('RGB_L','Thermal_L','Event_L')}
        return {'dataset':'DSERT-RoLL','sequence':SEQUENCE,'frame':'67','timestamp_raw':str(f['time_stamp']),'timestamp_units':'not asserted','sensors':sensors,'gt':[{'box':b[:7].tolist(),'class':str(n)} for b,n in zip(f['annos']['gt_boxes_livox'],f['annos']['name'])], 'calibration':cameras,'coordinates':'Livox local frame; metres; center XYZ, length/width/height, yaw about +Z'}
    def points(self,sensor):
        if sensor not in ('lidar','radar'): raise ValueError('Not a point sensor')
        a=np.load(io.BytesIO(self.read(sensor)),allow_pickle=False)
        p=np.stack([a['x'],a['y'],a['z'],a['intensity' if sensor=='lidar' else 'doppler']],axis=1)
        if sensor=='radar':
            cal=self.label()[0]['calibration']; T=np.linalg.inv(cal['Livox']['Thermal_L'])@cal['Radar']['Thermal_L']
            p[:,:3]=(np.c_[p[:,:3],np.ones(len(p))]@T.T)[:,:3]
        p=p[np.isfinite(p).all(axis=1)]
        return p[::max(1,math.ceil(len(p)/25000))].astype('<f4').tobytes()
