"""Check archived bootstrap arithmetic and output structure without scoring."""
import json
from pathlib import Path
import sys

import numpy as np

DRIVES = ('dusk_clear_0', 'night_rain_0', 'night_rain_1', 'night_rain_2')


def read(path):
    return json.loads(path.read_text())


def audit(raw, m3, report):
    reps = read(raw / 'replicate-values.json')
    intervals = read(raw / 'intervals.json')
    eligible = read(m3 / 'uncertainty/confidence-intervals.json')
    base = read(m3 / 'baseline/point-estimates.json')['readings']
    omissions = read(raw / 'leave-one-unit.json')
    block_counts = read(m3 / 'uncertainty/complete.json')['block_counts']
    output = read(report / 'results.json')
    widths = ('50', '100', '200')
    assert tuple(sorted(reps, key=int)) == widths
    assert len(omissions['source']) == 22
    with np.load(str(m3 / 'uncertainty/replicates-1000.npz'), allow_pickle=False) as packed:
        names = packed['names'].tolist()
        for width in widths:
            values = reps[width]
            assert len(values) == 1000
            for drive, count in block_counts[width].items():
                removed = sorted(row['removed_block'] for row in omissions['target'][width] if row['drive']==drive)
                assert removed == list(range(count))
            matrix = packed['width_' + width]
            frozen = matrix[:, [names.index(d) for d in DRIVES]]
            s5 = matrix[:, names.index('S5')][:, None]
            def metric(name):
                return np.array([row[name] for row in values], dtype=float)
            for m in ('A3','A4'):
                ap = metric(m+'/ap')
                cp = ap - frozen
                drop = s5 - frozen
                np.testing.assert_allclose(cp, metric(m+'/recovery'), rtol=0, atol=1e-12)
                np.testing.assert_allclose(s5-ap, metric(m+'/gap'), rtol=0, atol=1e-12)
                np.testing.assert_allclose(cp.mean(axis=1), metric(m+'/equal_drive_mean_recovery'), rtol=0, atol=1e-12)
                allow = np.array([base['S5']['ap_points'] > base[d]['ap_points'] and
                                  eligible[width][d+'/total_loss']['ci95'][0] > 0 for d in DRIVES])
                ratio = np.divide(100*cp, drop, out=np.full_like(cp, np.nan), where=allow & (drop!=0))
                np.testing.assert_allclose(ratio, metric(m+'/percent_recovered'), rtol=0, atol=1e-12)
                mean_drop = matrix[:, names.index('equal_drive_mean/total_loss')]
                permit_mean = eligible[width]['equal_drive_mean/total_loss']['estimate'] > 0 and (
                    eligible[width]['equal_drive_mean/total_loss']['ci95'][0]>0)
                mean_ratio = np.divide(100*cp.mean(axis=1), mean_drop, out=np.full(len(cp), np.nan),
                                       where=permit_mean & np.isfinite(mean_drop) & (mean_drop!=0))
                np.testing.assert_allclose(mean_ratio, np.array(output['equal_drive_ratios'][width][m]['replicates'],
                                           dtype=float), rtol=0, atol=1e-12)
            np.testing.assert_allclose(metric('A3/ap')-metric('A4/ap'), metric('A3_minus_A4'), rtol=0, atol=1e-12)
            for name, computed in intervals[width].items():
                val = metric(name)
                columns = [val] if val.ndim == 1 else val.T
                records = [computed] if isinstance(computed, dict) else computed
                assert len(columns)==len(records)
                for column, record in zip(columns, records):
                    finite = column[np.isfinite(column)]
                    assert record['valid']==len(finite) and record['fraction']==len(finite)/1000
                    if len(finite):
                        np.testing.assert_allclose(record['interval'], np.percentile(finite, [2.5, 97.5]),
                                                   rtol=0, atol=1e-12)
                    else:
                        assert record['interval'] is None
    assert len(list((report/'figures').glob('*.svg'))) == len(list((report/'figures').glob('*.png'))) == 10
    print('PASS: paired arithmetic, ratio eligibility, intervals and valid fractions, leave-one inventory and figure exports')


if __name__ == '__main__':
    audit(*(Path(p) for p in sys.argv[1:]))
