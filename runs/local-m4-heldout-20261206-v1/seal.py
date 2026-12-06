"""Independently validate completed shards, never compute study AP."""
from collections import Counter
from datetime import datetime
import csv
import json
from pathlib import Path
import re
import sys

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[1]
sys.path[:0]=[str(REPO/'runs/local-bulk-acquisition-20261206-v1'),
              str(REPO/'runs/local-m4-preparation-20261206-v1')]
from bulk_io import load, file_hash, put_json, verify_complete, verify_file
from folds import audit

ROOT=Path.home()/'dsert-build/private-M4-heldout-20261206-v1'
_,roster=audit()
shards={}
models={}
frames=0
strict_fail=0
all_rows=[]
ranges=[]
for method in ('A3','A4'):
    for drive,keys in roster.items():
        label=method+'-'+drive
        proof=load(HERE/'checkpoint-preflight.json')[label]
        group=ROOT/label
        metrics=Counter()
        dates=[]
        maxima={}
        material=[]
        for number in sorted({s for s,_ in keys.values()}):
            directory=group/('shard-%02d'%number)
            expected=sorted(x for x,(s,_) in keys.items() if s==number)
            if not (directory/'frames.json').exists():
                continue
            records=load(directory/'frames.json')
            if (directory/'complete.json').is_file():
                path=directory/'complete.json'
                finished=verify_complete(directory,load(path)['plan_sha256'])
                assert finished['original_ids']==expected and sorted(map(int,records))==expected
                assert finished['checkpoint_sha256']==proof['checkpoint_sha256']
                shards[str(directory.relative_to(ROOT))]=file_hash(path)
                metrics['sealed_frames']+=len(expected)
            earliest=None
            latest=None
            for ident,row in records.items():
                frame=int(ident)
                assert frame in expected and frame==row['original_id'] and row['drive']==drive
                assert row['adaptation_checkpoint_sha256']==proof['checkpoint_sha256']
                assert row['input_receipt_sha256']==keys[frame][1]
                file=directory/row['artifact']
                verify_file(file,row)
                t=file.stat().st_mtime
                earliest=t if earliest is None else min(earliest,t)
                latest=t if latest is None else max(latest,t)
                assert row['suppression']['suppress_event'] and row['suppression']['suppress_radar']==(drive!='dusk_clear_0')
                trace=row['suppression_trace']
                assert trace['nonzero_counts']['event_before']==trace['nonzero_counts']['event_after']==0
                metrics['saved_frames']+=1
                info=row['proposal_compatibility']
                metrics['eligible_gt']+=info['eligible_gt']
                metrics['recalled_frozen']+=info['recalled_frozen']
                metrics['recalled_adapted']+=info['recalled_adapted']
                metrics['native_proposals']+=info['counts'][0]
                metrics['adapted_proposals']+=info['counts'][1]
                if info['material']:
                    material.append(dict(frame=frame,**info))
                if not all(x['passed'] for x in info['tensors'].values()):
                    strict_fail+=1
                    metrics['strict_failure_frames']+=1
                for name,d in info['tensors'].items():
                    metrics[name+'_strict_failure_frames']+=int(not d['passed'])
                    metrics[name+'_bitwise_frames']+=int(d['exact'])
                    if 'max_abs' in d:
                        prior=maxima.setdefault(name,dict(abs=0.,relative=0.))
                        prior['abs']=max(prior['abs'],d['max_abs'])
                        prior['relative']=max(prior['relative'],d['max_relative_nonzero_reference'])
            if earliest is not None:
                dates.append(latest-earliest)
                ranges.append((datetime.fromtimestamp(earliest+2),datetime.fromtimestamp(latest)))
        frames+=metrics['sealed_frames']
        log=ROOT/(label+'.log')
        for line in log.read_text().splitlines() if log.exists() else []:
            if "'event': 'progress'" in line:
                from ast import literal_eval
                all_rows.append(literal_eval(line))
        time_path=ROOT/(label+'-resources.log')
        resources={}
        if time_path.exists() and time_path.stat().st_size:
            content=time_path.read_text()
            for key,pattern in (('wall_time',r'Elapsed \(wall clock\) time \(h:mm:ss or m:ss\):\s+([0-9:.]+)'),
                                 ('peak_rss_kib',r'Maximum resident set size \(kbytes\):\s+(\d+)')):
                t=re.search(pattern,content)
                if t:
                    resources[key]=t[1] if key=='wall_time' else int(t[1])
        models[label]=dict(metrics=dict(metrics),maxima=maxima,material=material,
                           progress=all_rows[-1] if all_rows and all_rows[-1]['method']==method and
                           all_rows[-1]['drive']==drive else None,resources=resources,
                           inner_shard_seconds=sum(dates))
complete=sum(row['metrics'].get('sealed_frames',0)==len(roster[label.split('-',1)[1]])
             and not row['material'] for label,row in models.items())
summary=dict(predictions=frames,complete_models=complete,strict_failure_frames=strict_fail,models=models)
with (ROOT/'gpu.csv').open() as stream:
    values=[row for row in csv.reader(stream) if len(row)==6]
steady=[int(row[1]) for row in values if any(a<=datetime.strptime(row[0].strip(),'%Y/%m/%d %H:%M:%S.%f')<=b
                                            for a,b in ranges)]
row_summary=dict(device_vram_peak_mib=max(int(row[3]) for row in values),
                 temperature_peak_c=max(int(row[5]) for row in values),
                 steady_gpu_samples=len(steady),steady_gpu_percent=sum(steady)/len(steady) if steady else None,
                 peak_pytorch_allocated_bytes=max((x['peak_allocated'] for x in all_rows),default=0),
                 peak_pytorch_reserved_bytes=max((x['peak_reserved'] for x in all_rows),default=0))
def parse_time(value):
    return sum(float(x)*60**i for i,x in enumerate(reversed(value.split(':'))))
row_summary['model_process_wall_seconds']=sum(parse_time(x['resources']['wall_time'])
                                                 for x in models.values() if 'wall_time' in x['resources'])
row_summary['host_peak_rss_kib']=max((x['resources'].get('peak_rss_kib',0) for x in models.values()),default=0)
swap=[int(r.split()[2]) for r in (ROOT/'host.log').read_text().splitlines()
      if r.split() and r.split()[0].isdigit()]
row_summary['host_swap_peak_kib']=max(swap,default=0)
summary.update(resources=row_summary)
put_json(HERE/'summary.json',summary,True)
if frames==17992 and complete==8 and len(shards)==18:
    put_json(ROOT/'prediction-seal.json',dict(predictions=frames,complete_models=complete,shards=shards,
               public_summary_sha256=file_hash(HERE/'summary.json')))
    (ROOT/'prediction-seal.json').chmod(0o400)
    print(file_hash(ROOT/'prediction-seal.json'))
print(json.dumps({k:summary[k] for k in ('predictions','complete_models','strict_failure_frames','resources')}))
