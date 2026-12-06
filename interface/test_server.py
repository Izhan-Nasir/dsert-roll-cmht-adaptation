import importlib.util, json, os, tempfile, unittest
from pathlib import Path
spec=importlib.util.spec_from_file_location('server',Path(__file__).with_name('server.py'))
s=importlib.util.module_from_spec(spec); spec.loader.exec_module(s)

class AdapterTests(unittest.TestCase):
    def test_rejects_unapproved_paths(self):
        for drive,frame,sensor in [('../etc','0','rgb'),('dusk_clear_0','../1','rgb'),('dusk_clear_0','0','../../etc/passwd')]:
            self.assertIsNone(s.file_for(drive,frame,sensor))
    def test_contract(self):
        c=s.read_json(s.REPO/'runs/local-bulk-acquisition-20261206-v1/scoring-contract-v1.json')
        self.assertEqual((c['status'],c['target']['frames'],c['target']['excluded']),('approved',8996,17))
    def test_verified_sample(self):
        if not s.ROOT.is_dir(): self.skipTest('private geometry sample not configured')
        self.assertIn('90',s.frames('dusk_clear_0'))
        m=s.metadata('dusk_clear_0','90')
        self.assertEqual(len(m['yaw_boxes']),3)
        p=s.points(s.file_for('dusk_clear_0','90','lidar'))
        self.assertLessEqual(len(p),20000*16)
        self.assertEqual(len(p)%16,0)
        self.assertTrue(m['smoke']['detector_executed'])
    def test_smoke_predictions_and_digest(self):
        from prediction_adapter import numeric_npz
        summaries=s.read_json(s.REPO/'runs/local-cmht-target-smoke-20261206-v1/summary.json')
        if not s.SMOKE.is_dir(): self.skipTest('private smoke outputs not configured')
        expected={'dusk_clear_0':(23,23),'night_rain_0':(20,20),'night_rain_1':(16,18),'night_rain_2':(11,12)}
        for drive,counts in expected.items():
            path=s.SMOKE/drive/'private-outputs.npz'
            out=numeric_npz(path,summaries[drive]['artifact_sha256'])
            self.assertEqual((len(out['predictions']),len(out['proposals'])),counts)
            with self.assertRaises(ValueError): numeric_npz(path,'0'*64)
    def test_sensor_service_contract(self):
        if not s.ROOT.is_dir(): self.skipTest('sample unavailable')
        dusk=s.metadata('dusk_clear_0','90')['sensor_services']['services']
        by={x['base']['sensor']:x for x in dusk}
        self.assertEqual(by['lidar']['base']['verification'],'verified')
        self.assertEqual(by['radar']['base']['model_input_policy'],'enabled')
        self.assertEqual(by['event']['base']['status'],'not_supported')
        night=s.metadata('night_rain_0','0')['sensor_services']['services']
        self.assertEqual(next(x for x in night if x['base']['sensor']=='radar')['base']['model_input_policy'],'suppressed')
        self.assertIsNone(by['rgb']['optional']['timestamp'])
    def test_source_smoke_modes(self):
        from prediction_adapter import numeric_npz
        if not s.SOURCE_SMOKE.is_dir(): self.skipTest('source smoke unavailable')
        for mode, count in [('S5',3),('SE',3),('SER',2)]:
            summary=s.read_json(s.REPO/'runs/local-suppression-verification-20261206-v1'/(mode+'-summary.json'))
            result=numeric_npz(s.SOURCE_SMOKE/s.SOURCE_MODE_DIRS[mode]/'private-outputs.npz',summary['artifact_sha256'])
            self.assertEqual(len(result['predictions']),count)
    def test_invalid_npy_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'bad.npy'; p.write_bytes(b'not a numpy file')
            with self.assertRaises(ValueError): s.points(p)
if __name__ == '__main__': unittest.main()
