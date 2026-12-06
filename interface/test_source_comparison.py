import ast, io, json, tempfile, unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import server
from source_scene import SourceScene, SEQUENCE, NAMES

class SourceComparisonTests(unittest.TestCase):
    def setUp(self):
        self.scene=server.SOURCE_SCENE
        if not self.scene.root.exists(): self.skipTest('private source scene unavailable')
    def test_verified_scene_identity_and_gt(self):
        m=self.scene.metadata()
        self.assertEqual((m['dataset'],m['sequence'],m['frame']),('DSERT-RoLL',SEQUENCE,'67'))
        self.assertTrue(all(v['status']=='verified' for v in m['sensors'].values()))
        self.assertEqual(len(m['gt']),1)
        self.assertEqual(m['gt'][0]['class'],'Vehicle')
        np.testing.assert_allclose(m['gt'][0]['box'][:3],[60.77382768,4.26285739,-1.16497324])
    def test_source_points_and_radar_transform(self):
        lidar=np.frombuffer(self.scene.points('lidar'),dtype='<f4').reshape(-1,4)
        raw=np.load(io.BytesIO(self.scene.read('lidar')),allow_pickle=False)
        self.assertEqual(len(raw),44254);self.assertEqual(len(lidar),22127)
        np.testing.assert_array_equal(lidar[:,:3],np.stack([raw['x'],raw['y'],raw['z']],axis=1)[::2])
        radar=np.frombuffer(self.scene.points('radar'),dtype='<f4').reshape(-1,4)
        self.assertEqual(len(radar),906);self.assertTrue(np.isfinite(radar).all())
        raw=np.load(io.BytesIO(self.scene.read('radar')),allow_pickle=False)
        cal=self.scene.label()[0]['calibration'];T=np.linalg.inv(cal['Livox']['Thermal_L'])@cal['Radar']['Thermal_L']
        xyz=np.c_[raw['x'],raw['y'],raw['z'],np.ones(len(raw))]@T.T
        np.testing.assert_allclose(radar[:,:3],xyz[:,:3],rtol=1e-6,atol=1e-5)
    def test_reject_modified_label_before_unpickle(self):
        with tempfile.TemporaryDirectory() as tmp:
            s=SourceScene(server.SOURCE_SMOKE,server.REPO);s.root=Path(tmp)
            p=s.root/SEQUENCE/NAMES['label'];p.parent.mkdir(parents=True);p.write_bytes(b'invalid pickle')
            with patch('source_scene.pickle.loads',side_effect=AssertionError('must not unpickle')):
                with self.assertRaisesRegex(ValueError,'digest'):s.label()
    def test_missing_scene_and_traversal(self):
        with tempfile.TemporaryDirectory() as tmp:
            s=SourceScene(server.SOURCE_SMOKE,server.REPO);s.root=Path(tmp)
            with self.assertRaises(FileNotFoundError):s.read('lidar')
            with self.assertRaises(ValueError):s.read('../../etc/passwd')
    def test_projection_matches_pinned_routine(self):
        path=Path.home()/'dsert-build/detector-v2-source/detection/al3d_det/datasets/dsert/dsert_dataset.py'
        if not path.exists():self.skipTest('pinned source unavailable')
        tree=ast.parse(path.read_text());fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='project_livox_to_rgb_l')
        ns={'np':np};exec(compile(ast.Module(body=[fn],type_ignores=[]),str(path),'exec'),ns)
        m=self.scene.metadata();points=np.array([m['gt'][0]['box'][:3]])
        for cam in m['calibration'].values():
            K=np.array(cam['intrinsic']);T=np.array(cam['lidar_to_camera']);uv,z=ns[fn.name](points,K,T,cam['shape_wh'])
            p=(np.c_[points,np.ones(len(points))]@T.T)[:,:3]
            projected=np.c_[K[0,0]*p[:,0]/p[:,2]+K[0,2],K[1,1]*p[:,1]/p[:,2]+K[1,2]]
            np.testing.assert_allclose(projected,uv,atol=1e-9)

if __name__=='__main__':unittest.main()
