"""Compare exact frozen-label range budgets offline."""
import json
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"scripts"))
from plan_cmht_label_ranges import plan

home=Path.home()/"dsert-build"
base=home/"private-cmht-geometry-20261206-v1"
indexes=home/"private-cmht-index-20261206-v1"
evidence=Path(__file__).resolve().parent
receipts=[json.loads(line) for line in (evidence/"index-receipt.jsonl").read_text().splitlines()]
acquisition=receipts[-1]
assert len(receipts)==5 and all(row["status"]=="PASS" for row in receipts[:-1])
inputs={}
for row in receipts[:-1]:
    drive=row["drive"]
    read=lambda p: json.loads(p.read_text())
    inputs[drive]=(read(indexes/(drive+".json")),read(base/drive/"manifest.json"),
                   set(read(base/drive/"frame-ids.json")["eligible"]))

options=[]
for span in (65536,262144,1048576):
    for gap in (0,64,512,8192):
        options.append((gap,span,False))
options.append((0,1048576,True))
plans,report={},[]
for gap,span,individual in options:
    plans[gap,span,individual]={drive:plan(*args,max_gap=gap,max_span=span,individual=individual)
                                for drive,args in inputs.items()}
    drives=plans[gap,span,individual]
    row={key:sum(p[key] for p in drives.values()) for key in
         ("requests","body_bytes","gap_bytes","compressed_members","unpacked_members")}
    row.update(max_gap=gap,max_span=span,individual=individual,
               peak_group_bytes=max(p["peak_group_bytes"] for p in drives.values()),
               with_index_bytes=row["body_bytes"]+acquisition["index_body_bytes"],
               by_drive={drive:{key:p[key] for key in ("requests","body_bytes","gap_bytes","peak_group_bytes")}
                         for drive,p in drives.items()})
    report.append(row)

# Lexicographic policy: minimize gap bytes, then requests, then scratch.
best=min((row for row in report if not row["individual"]),
         key=lambda row:(row["gap_bytes"],row["requests"],row["peak_group_bytes"]))
by_drive=plans[best["max_gap"],best["max_span"],False]
private=dict(max_gap=best["max_gap"],max_span=best["max_span"],
             already_transferred_index_bytes=acquisition["index_body_bytes"],
             drives={drive:dict(value,archive=inputs[drive][0]["archive"],
                                archive_bytes=inputs[drive][0]["archive_bytes"],eligible=len(inputs[drive][2]))
                     for drive,value in by_drive.items()})
with (indexes/"recommended-label-plan.json").open("x") as file:
    json.dump(private,file,separators=(",",":"))
(evidence/"plan-comparison.json").write_text(json.dumps(dict(options=report,recommended=best),indent=2)+"\n")
for row in report:
    print({k:row[k] for k in ("max_gap","max_span","individual","requests","body_bytes","gap_bytes","peak_group_bytes")})
print("Recommended",best)
