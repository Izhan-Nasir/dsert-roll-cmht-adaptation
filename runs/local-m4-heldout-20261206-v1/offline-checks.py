"""Check planned formulas and sampler alignment without study AP."""
import numpy as np
from recovery import contrast
from compatibility import compare,recall_flags
from pathlib import Path
import json

s=Path.home()/'dsert-build/private-M3-sealed-v1-W6eREP'
inputs=json.loads((s/'inputs/scoring-inputs.json').read_text())['modes']['S5']
seq=sorted({k.rsplit('/',1)[0] for k in inputs})
a,b=np.random.RandomState(2026),np.random.RandomState(2026)
widths=json.loads((s/'uncertainty/complete.json').read_text())['block_counts']
drives=('dusk_clear_0','night_rain_0','night_rain_1','night_rain_2')
for _ in range(1000):
    original=a.choice(seq,22,replace=True)
    replay=b.choice(22,22,replace=True)
    assert list(original)==[seq[i] for i in replay]
    for w in ('50','100','200'):
        for d in drives:
            n=widths[w][d]
            np.testing.assert_array_equal(a.randint(0,n,size=n),b.randint(0,n,size=n))
v=contrast(80,np.array([50.,60.,70.,90.]),[35,85,75,95],[50,70,71,85],
           np.array([True,True,True,False]))
np.testing.assert_equal(v['A3/recovery'],[-15.,25.,5.,5.])
np.testing.assert_allclose(v['A3/percent_recovered'][:3],[-50.,125.,50.])
assert np.isnan(v['A3/percent_recovered'][3])
ref=np.array([0.1,4.0],np.float32)
actual=np.array([0.1001,4.0],np.float32)
assert not compare(ref,actual)['passed']
box=np.array([[15,0,0,4,2,2,0]],np.float32)
assert recall_flags(box,box)==[True]
assert recall_flags(box,box[:0])==[False]
print('PASS: paired RNG consumption, signed contrasts, ratio gating, proposal tolerance and recall fixtures. No AP run.')
