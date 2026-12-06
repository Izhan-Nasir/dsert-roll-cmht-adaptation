"""Extract small reviewed feasibility and planning evidence."""
from pathlib import Path
import csv
import json
import math
import re
from statistics import mean

HERE=Path(__file__).resolve().parent
root=Path((HERE/'private-run-path.txt').read_text().strip())


def load(path):
    return json.loads(path.read_text())


def time_receipt(path):
    if not path.is_file():
        return None
    data=path.read_text()
    def field(pattern):
        m=re.search(pattern,data)
        return m[1] if m else None
    wall=field(r'Elapsed \(wall clock\) time \(h:mm:ss or m:ss\):\s+([\d:.]+)')
    if wall is None:
        return None
    return dict(seconds=sum(float(v)*60**i for i,v in enumerate(reversed(wall.split(':')))),
                peak_rss_kib=int(field(r'Maximum resident set size \(kbytes\):\s+(\d+)')),
                exit_code=int(field(r'Exit status:\s+(\d+)')))


def stats(series):
    return dict(mean=mean(series),peak=max(series),samples=len(series))


result={'methods':{},'holdout':'night_rain_0','production_training_approved':False}
for method in ('A3','A4'):
    folder=root/method
    run=time_receipt(root/(method+'-resources.log'))
    restore=time_receipt(root/(method+'-restore-resources.log'))
    row=dict(execution_resources=run,restore_resources=restore)
    result['methods'][method]=row
    if not (folder/'result.json').exists():
        continue
    data=load(folder/'result.json')
    check=load(folder/'checkpoint-coverage.json')
    row.update(data)
    row['parameters_total']=check['parameter_count']
    row['state_entries']=check['matched']
    row['expected_trainable_parameters']=73728 if method=='A3' else 3072
    row['checkpoint_bytes']=(folder/'update-0001.pt').stat().st_size
    row['restore_verification']=load(folder/'restore/verification.json') if (folder/'restore/verification.json').exists() else None
with (root/'gpu.csv').open() as stream:
    samples=[line for line in csv.reader(stream) if len(line)==5 and all(x.strip().isdigit() for x in line[1:])]
result['aggregate_gpu']=dict(compute_percent=stats([int(x[1]) for x in samples]),
                             memory_activity_percent=stats([int(x[2]) for x in samples]),
                             used_mib=stats([int(x[3]) for x in samples]))
rows=list(result['methods'].values())
if all((row.get('restore_verification') or {}).get('status')=='PASS' for row in rows):
    a,b=rows
    assert a['identity']['schedule']==b['identity']['schedule']
    fit_estimates={}
    for method,row in result['methods'].items():
        per_frame=[item['prep_s']+item['forward_s']+item['backward_s'] for item in row['records']]
        update=row['optimizer_s']
        start=row['execution_resources']['seconds']-sum(per_frame)-update
        recovery=row['restore_resources']['seconds']
        # Allow a full 5 s for each atomic retained checkpoint and
        # an independent restore per fit. Use the slowest exposure.
        estimate=max(per_frame)*1024+256*update+start+4*5+recovery
        fit_estimates[method]=dict(estimate_seconds=estimate,checkpoint_count=4,
            startup_s=start,slowest_exposure_s=max(per_frame),optimizer_step_s=update,
            checkpoint_allowance_s=20,restore_s=recovery,
            ceiling_seconds=math.ceil(estimate*1.2/60)*60)
    result['production_estimate']=dict(per_fit=fit_estimates,fits=8,contingency=.2,
        training_ceiling_seconds=4*sum(item['ceiling_seconds'] for item in fit_estimates.values()),
        adapted_inference_planning_minutes=[61.7,91.7],checkpoint_count=32,
        minimum_checkpoint_payload_bytes=16*sum(row['checkpoint_bytes'] for row in rows),
        statistical_work_planning_minutes=[25,60],statistical_work_unmeasured=True)
(HERE/'summary.json').write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
