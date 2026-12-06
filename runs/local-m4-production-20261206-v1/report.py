"""Aggregate sealed training chunks and render fold loss curves."""
import csv
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
import re
from statistics import mean
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]/'runs/local-m4-preparation-20261206-v1'))
from folds import load,digest

root=Path.home()/'dsert-build/private-M4-production-20261206-v1'
methods=('A3','A4')
drives=('dusk_clear_0','night_rain_0','night_rain_1','night_rain_2')
totals=dict(fits=0,verified_updates=0,verified_exposures=0,checkpoints=0)
fig, axes=plt.subplots(2,4,figsize=(15,7),sharex=True)
report={}
intervals=[]
for col,drive in enumerate(drives):
    for row,method in enumerate(methods):
        fit=root/('{}-{}'.format(method,drive))
        name=fit.name
        points=[]
        chunks=[]
        restored=None
        if (fit/'fresh-restore/complete.json').is_file():
            restored=load(fit/'fresh-restore/complete.json')
            assert restored['optimizer_updates']==256 and restored['status']=='PASS'
            totals['fits']+=1
        for step in (64,128,192,256):
            seal=fit/('verified-%04d.json'%step)
            if not seal.exists():
                continue
            cp=fit/('update-%04d.pt'%step)
            receipt=load(seal)
            assert digest(cp)==receipt['sha256'] and receipt['update']==step
            raw=fit/('updates-%04d.jsonl'%step)
            written=[json.loads(line) for line in raw.read_text().splitlines()]
            assert [x['update'] for x in written]==list(range(step-63,step+1))
            if restored:
                expected=next(r for r in restored['loss_receipts'] if r['chunk']==step)
                assert digest(raw)==expected['digest']
            points.extend(written)
            # File mtime is the final completed update. Crop the first
            # eight updates from every chunk for a steady-state sample.
            end=datetime.fromtimestamp(raw.stat().st_mtime)
            start=datetime.fromtimestamp(raw.stat().st_mtime-
                written[-1]['elapsed_seconds']+written[7]['elapsed_seconds'])
            intervals.append((start,end,name))
            chunks.append(dict(update=step,checkpoint=cp.name,sha256=receipt['sha256'],loss_sha256=digest(raw)))
            totals['checkpoints']+=1
            totals['verified_updates']+=64
            totals['verified_exposures']+=256
        current=axes[row][col]
        current.set_title(method+' · '+drive.replace('_',' '))
        current.set_xlabel('Optimizer update')
        current.set_ylabel('Mean loss per exposure')
        if not points:
            continue
        identity=load(fit/'identity.json')
        exposures=[item['exposure'] for step in points for item in step['records']]
        assert exposures==identity['schedule'][:len(exposures)] and not any(x['drive']==drive for x in exposures)
        x=[p['update'] for p in points]
        for label,key in [('Native dense','rpn_loss'),('Native ROI','rcnn_loss'),('Total',None)]:
            losses=[mean(t['components'][key] if key else t['loss'] for t in p['records']) for p in points]
            current.plot(x,losses,linewidth=.75,label=label)
        current.legend(fontsize=7)
        def extrema(key):
            values={}
            for p in points:
                for label,value in p[key].items():
                    values.setdefault(label,[]).append(value)
            return {k:dict(min=min(v),max=max(v),mean=mean(v)) for k,v in values.items()}
        def timing(suffix):
            path=root/(name+suffix)
            if not path.exists():
                return None
            text=path.read_text()
            m=re.search(r'Elapsed \(wall clock\) time \(h:mm:ss or m:ss\):\s+([\d:.]+)',text)
            if not m:
                return None
            return dict(seconds=sum(float(v)*60**i for i,v in enumerate(reversed(m[1].split(':')))),
                        peak_rss_kib=int(re.search(r'Maximum resident set size \(kbytes\):\s+(\d+)',text)[1]))
        report[name]=dict(chunks=chunks,updates=len(points),exposures=len(exposures),fresh_restore=restored,
            schedule_sha256=sha256(json.dumps(identity['schedule'],sort_keys=True).encode()).hexdigest(),
            frozen_digest=identity['frozen_digest'],gradient_norm=extrema('gradient_norm'),
            effective_weight_change_norm=extrema('effective_weight_change_norm'),
            peak_pytorch_allocated=max(p['peak_allocated'] for p in points),
            peak_pytorch_reserved=max(p['peak_reserved'] for p in points),
            forward_s=sum(t['forward_s'] for p in points for t in p['records']),
            backward_s=sum(t['backward_s'] for p in points for t in p['records']),
            optimizer_and_integrity_s=sum(p['optimizer_s'] for p in points),
            training_process=timing('-resources.log'),restore_process=timing('-restore-resources.log'))
for drive in drives:
    first=report.get('A3-'+drive)
    second=report.get('A4-'+drive)
    if first and second:
        assert first['schedule_sha256']==second['schedule_sha256']
fig.tight_layout()
fig.savefig(str(HERE/'loss-curves.png'),dpi=150)
with (root/'gpu.csv').open() as stream:
    gpu=[r for r in csv.reader(stream) if len(r)==6 and all(x.strip().isdigit() for x in r[1:])]
active=[]
for sample in gpu:
    when=datetime.strptime(sample[0].strip(),'%Y/%m/%d %H:%M:%S.%f')
    for start,end,name in intervals:
        if start<=when<=end:
            active.append(sample)
            break
output=dict(totals=totals,fits=report,gpu=dict(samples=len(gpu),all_run_utilization_mean=mean(int(x[1]) for x in gpu),
              steady_samples=len(active),steady_utilization_mean=mean(int(x[1]) for x in active) if active else None,
              steady_fraction_at_least_80=sum(int(x[1])>=80 for x in active)/len(active) if active else None,
              device_memory_peak_mib=max(int(x[3]) for x in gpu),temperature_peak_c=max(int(x[5]) for x in gpu)))
timings=[t for fit in report.values() for t in (fit['training_process'],fit['restore_process']) if t]
swap=[int(row.split()[2]) for row in (root/'host.log').read_text().splitlines()
      if row.split() and row.split()[0].isdigit()]
output['resources']=dict(process_seconds=sum(x['seconds'] for x in timings),
    peak_host_rss_kib=max((x['peak_rss_kib'] for x in timings),default=0),
    peak_host_swap_kib=max(swap,default=0),
    peak_reserved_bytes=max((x['peak_pytorch_reserved'] for x in report.values()),default=0),
    peak_allocated_bytes=max((x['peak_pytorch_allocated'] for x in report.values()),default=0))
(HERE/'summary.json').write_text(json.dumps(output,indent=2,sort_keys=True)+'\n')
print(json.dumps(output['totals']))
