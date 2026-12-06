import unittest
import numpy as np

import server
from bulk_catalog import event_slice, read_sensor


class RecordedIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.catalog = server.sealed_frames(server.BULK_ROOT)
        self.source = ('source', 'Clear/2025_04_15_08_25_27', '67')
        if self.source not in self.catalog:
            self.skipTest('Sealed source frame unavailable')

    def test_source_recordings_require_exact_identity_and_digest(self):
        assets = self.catalog[self.source]
        records = server.recorded_models(self.source, assets)
        self.assertEqual({key: len(value['predictions']) for key, value in records.items()},
                         {'S5': 3, 'SE': 3, 'SER': 2})
        self.assertEqual(server.recorded_models((*self.source[:2], '68'), assets), {})
        bad = dict(assets)
        path, evidence, suffix = bad['lidar']
        bad['lidar'] = path, dict(evidence, sha256='0'*64), suffix
        self.assertEqual(server.recorded_models(self.source, bad), {})

    def test_event_bins_decode_distinct_signed_planes(self):
        raw, _ = read_sensor(server.BULK_ROOT, self.catalog[self.source]['event'])
        first = np.frombuffer(event_slice(raw, 0), dtype='<f4')
        last = np.frombuffer(event_slice(raw, 4), dtype='<f4')
        self.assertEqual(len(first), 576*352)
        self.assertFalse(np.array_equal(first, last))
        self.assertTrue(np.any(first < 0) and np.any(first > 0))
        with self.assertRaises(ValueError):
            event_slice(raw, 5)

    def test_target_nearby_frame_does_not_inherit_predictions(self):
        target = ('target', 'dusk_clear_0', '90')
        if target not in self.catalog:
            self.skipTest('Sealed CMHT frame unavailable')
        self.assertIn('frozen-target', server.recorded_models(target, self.catalog[target]))
        next_frame = (*target[:2], '91')
        self.assertEqual(server.recorded_models(next_frame, self.catalog.get(next_frame, {})), {})
