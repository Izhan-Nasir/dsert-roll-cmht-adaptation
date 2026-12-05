"""Reconcile verified journals and pool per-annotation audit statistics."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath
import sys
import zlib

import numpy as np

repo=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(repo/"scripts"))
from convert_cmht_geometry import CLASSES, box_arrays, region_mask

TILT=1e-6
Q=[0,50,95,99,100]
home=Path.home()/"dsert-build"
manifests=home/"private-cmht-geometry-20261206-v1"
indexes=home/"private-cmht-index-20261206-v1"
labels=home/"private-cmht-label-audit-v1"
evidence=Path(__file__).resolve().parent


class Population:
    def __init__(self):
        self.frames=0
        self.classes=Counter()
        self.vehicle_frames=0
        self.regions=Counter()
        self.rows=[]

    def add(self,objects):
        self.frames+=1
        self.classes.update(obj["obj_type"] for obj in objects)
        vehicles=[obj for obj in objects if CLASSES.get(obj["obj_type"])=="Vehicle"]
        boxes,full,yaw=box_arrays(vehicles)
        inside=region_mask(boxes)
        if inside.any():
            self.vehicle_frames+=1
        for i,(obj,corners,flat) in enumerate(zip(vehicles,full,yaw)):
            x,y=boxes[i,:2]
            radius=float(np.hypot(x,y))
            azimuth=float(np.arctan2(y,x))
            self.regions.update(behind=int(x<0),
                                beyond_radius=int(radius>np.nextafter(70.,np.inf)),
                                outside_azimuth=int(abs(azimuth)>np.nextafter(np.deg2rad(35.),np.inf)),
                                outside_union=int(not inside[i]))
            angles=obj["psr"]["rotation"]
            delta=np.linalg.norm(corners-flat,axis=1)
            self.rows.append((bool(inside[i]),float(angles["x"]),float(angles["y"]),radius,
                              float(np.degrees(azimuth)),delta))

    def stats(self,inside_only=False):
        rows=[item for item in self.rows if item[0] or not inside_only]
        def quantiles(values):
            return {str(q):float(np.percentile(values,q)) for q in Q} if len(values) else {}
        tilted=[item for item in rows if max(abs(item[1]),abs(item[2]))>TILT]
        return dict(vehicles=len(rows),tilted=len(tilted),tilted_percent=100*len(tilted)/len(rows) if rows else None,
                    roll_rad=quantiles([x[1] for x in rows]),pitch_rad=quantiles([x[2] for x in rows]),
                    box_max_corner_displacement_m=quantiles([x[5].max() for x in rows]),
                    pooled_corner_displacement_m=quantiles(np.concatenate([x[5] for x in rows])) if rows else {},
                    tilted_box_max_corner_displacement_m=quantiles([x[5].max() for x in tilted]),
                    range_m=quantiles([x[3] for x in rows]),signed_azimuth_degrees=quantiles([x[4] for x in rows]))

    def summary(self):
        return dict(frames=self.frames,annotations=sum(self.classes.values()),original_classes=dict(self.classes),
                    vehicles_within_region=sum(row[0] for row in self.rows),
                    vehicles_removed_by_rules_nonexclusive=dict(self.regions),
                    frames_without_in_region_vehicle=self.frames-self.vehicle_frames,
                    all_eligible_vehicle=self.stats(),in_region_vehicle=self.stats(True))


if __name__=="__main__":
    reviewed=json.loads((indexes/"recommended-label-plan.json").read_text())
    old=json.loads((labels/"audit.json").read_text())
    all_pop=Population()
    reports, ranges={},{}
    for drive,plan in reviewed["drives"].items():
        frozen=json.loads((manifests/drive/"frame-ids.json").read_text())
        manifest=json.loads((manifests/drive/"manifest.json").read_text())
        expected=set(frozen["eligible"])
        table={idx:next(row[1:] for row in entries if row[0]=="label")
               for idx,entries in manifest["frames"] if idx in expected}
        journal=labels/drive/"receipts.jsonl"
        records=[json.loads(line) for line in journal.read_text().splitlines()]
        record_by_name={row["member"]:row for row in records}
        planned_names={name for group in plan["ranges"] for name in group["members"]}
        assert len(records)==len(record_by_name)==len(expected)==len(planned_names)
        assert set(record_by_name)==planned_names=={row[0] for row in table.values()}
        assert {p.name for p in (labels/drive).glob("*.json")}=={PurePosixPath(name).name for name in planned_names}
        population=Population()
        for idx,(name,_,size,crc) in sorted(table.items()):
            record=record_by_name[name]
            blob=(labels/drive/PurePosixPath(name).name).read_bytes()
            assert (len(blob),zlib.crc32(blob),sha256(blob).hexdigest())==(size,crc,record["sha256"])
            assert (record["bytes"],record["crc32"])==(size,crc)
            objects=json.loads(blob)
            population.add(objects)
            all_pop.add(objects)
        reports[drive]=population.summary()
        assert (population.frames,len(population.rows),reports[drive]["frames_without_in_region_vehicle"])==(
            old[drive]["eligible_frames"],old[drive]["vehicles"],old[drive]["zero_in_region_vehicle_gt_frames"])
        ranges[drive]=dict(archive=plan["archive"],archive_bytes=plan["archive_bytes"],body_bytes=plan["body_bytes"],
                           verified_members=len(records),excluded=frozen["exclusions"],journal_sha256=sha256(journal.read_bytes()).hexdigest(),
                           ranges=[dict(g,start_inclusive=g["start"],end_inclusive=g["stop"]-1,
                                        verified_by_completed_extractor=True,members=len(g["members"])) for g in plan["ranges"]])
    summary=all_pop.summary()
    assert summary["frames"]==8996
    assert sum(len(d["excluded"]) for d in ranges.values())==17
    (evidence/"annotation-statistics.json").write_text(json.dumps(dict(tilt_definition="max(abs(roll), abs(pitch)) > 1e-6 radians",
                          quantiles=Q,drives=reports,overall=summary),indent=2)+"\n")
    (evidence/"range-receipt.json").write_text(json.dumps(dict(index_body_bytes=reviewed["already_transferred_index_bytes"],
                         label_body_bytes=sum(x["body_bytes"] for x in ranges.values()),drives=ranges),indent=2)+"\n")
