"""Summarize measurements from completed benchmark processes without inference."""
import csv
import datetime as dt
from hashlib import sha256
import json
from pathlib import Path
import re
import statistics
import sys

evidence=Path(__file__).resolve().parent
private=Path(sys.argv[1])
samples=[]
with (evidence/"gpu.csv").open() as file:
    for row in csv.reader(file):
        if len(row)==5 and all(x.strip().isdigit() for x in row[1:]):
            time=dt.datetime.strptime(row[0].strip(),"%Y/%m/%d %H:%M:%S.%f")
            samples.append((time,*map(int,row[1:])))


def local(value):
    return dt.datetime.fromisoformat(value).replace(tzinfo=None)


def quantile(values,fraction):
    index=(len(values)-1)*fraction
    low=int(index)
    return values[low]+(values[min(low+1,len(values)-1)]-values[low])*(index-low)


def moments(values):
    sorted_values=sorted(values)
    return dict(mean=statistics.mean(values),median=statistics.median(values),
                p95=quantile(sorted_values,.95),peak=max(values))


def gpu(window):
    if not window:
        return {}
    return dict(samples=len(window),compute=moments([v[1] for v in window]),
                memory_activity=moments([v[2] for v in window]),
                at_least_80_percent=100*sum(v[1]>=80 for v in window)/len(window),
                device_vram_peak_mib=max(v[4] for v in window))


def duration(text):
    # /usr/bin/time prints m:ss or h:mm:ss.
    total=0.
    for value in text.split(":"):
        total=total*60+float(value)
    return total


totals={}
for depth in (0,2):
    directory=private/("depth-"+str(depth))
    log=(evidence/("depth-"+str(depth)+"-process.log")).read_text()
    partial=directory/"frames.jsonl"
    if not partial.is_file():
        continue
    records=[json.loads(line) for line in partial.read_text().splitlines()]
    bundle=directory/"benchmark.json"
    state=json.loads(bundle.read_text()) if bundle.is_file() else {}
    for record in records:
        path=directory/("{}-{}-{}.npz".format(record["drive"],record["frame"],record["repeat"]))
        assert record["output_sha256"]==sha256(path.read_bytes()).hexdigest()
    (evidence/("depth-"+str(depth)+"-frame-receipts.jsonl")).write_bytes(partial.read_bytes())
    if not state:
        totals[str(depth)]=dict(completed_frames=len(records),status="INCOMPLETE")
        continue
    assert records==state["records"] and len(records)==16
    assert state["state_digest"]
    steady=[v for v in records if v["repeat"]>0]
    start,end=map(local,(state["steady_start"],state["steady_end"]))
    window=[v for v in samples if start<=v[0]<=end]
    intervals=[(local(row["gpu_start"]),local(row["gpu_end"])) for row in steady]
    active=[v for v in window if any(lo<=v[0]<=hi for lo,hi in intervals)]
    timings={key:moments([row[key] for row in steady]) for key in
             ("input_seconds","queue_wait_seconds","transfer_seconds","forward_seconds",
              "validate_and_write_seconds","consumer_seconds")}
    process_seconds=duration(re.search(r"Elapsed \(wall clock\) time .*:\s*([\d:.]+)",log).group(1))
    summary=dict(frames=16,steady_frames=12,process_seconds=process_seconds,
                 host_peak_rss_kib=int(re.search(r"Maximum resident set size \(kbytes\): (\d+)",log).group(1)),
                 process_cpu_percent=int(re.search(r"Percent of CPU .*: (\d+)%",log).group(1)),
                 steady_cpu_percent=100*state["steady_cpu_seconds"]/state["steady_seconds"],
                 model_init_seconds=state["model_init_seconds"],first_input_seconds=state["first_input_seconds"],
                 warm_pass_seconds=state["loop_seconds"]-state["steady_seconds"],
                 steady_seconds=state["steady_seconds"],
                 full_fps=16/process_seconds,steady_fps=12/state["steady_seconds"],
                 state_digest=state["state_digest"],timings=timings,
                 peak_allocated_bytes=max(row["peak_allocated_bytes"] for row in records),
                 peak_reserved_bytes=max(row["peak_reserved_bytes"] for row in records),
                 steady_gpu=gpu(window),steady_active_gpu=gpu(active))
    totals[str(depth)]=summary
    (evidence/("depth-"+str(depth)+"-coverage.json")).write_bytes((directory/"checkpoint-coverage.json").read_bytes())
if all(totals.get(str(d),{}).get("frames")==16 for d in (0,2)):
    a,b=totals["0"],totals["2"]
    totals["relative_percent"]=dict(steady=100*(b["steady_fps"]/a["steady_fps"]-1),
                                   end_to_end=100*(b["full_fps"]/a["full_fps"]-1))
    totals["absolute_peak_device_vram_mib"]=max(v[4] for v in samples)
(evidence/"summary.json").write_text(json.dumps(totals,indent=2,sort_keys=True)+"\n")
print(json.dumps(totals,indent=2,sort_keys=True))
