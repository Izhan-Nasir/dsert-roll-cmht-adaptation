"""Offline planner. No network calls or member extraction."""
import argparse
import json
from pathlib import Path


def group(spans, max_gap=8192, max_span=1048576):
    result = []
    for start, stop, name in sorted(spans):
        if not (0 <= start < stop and stop-start <= max_span):
            raise ValueError("Invalid or oversized member span: " + name)
        if result and start < result[-1]["stop"]:
            raise ValueError("Overlapping local members")
        if result and start-result[-1]["stop"] <= max_gap and stop-result[-1]["start"] <= max_span:
            last = result[-1]
            last["gap_bytes"] += start-last["stop"]
            last["stop"] = stop
            last["members"].append(name)
        else:
            result.append(dict(start=start, stop=stop, gap_bytes=0, members=[name]))
    return result


def plan(index, manifest, eligible, *, max_gap=8192, max_span=1048576, individual=False):
    entries = {row["name"]: row for row in index["members"]}
    assert len(entries) == len(index["members"])
    offsets = sorted(row["header_offset"] for row in entries.values() if row["header_offset"] < index["directory_offset"])
    if len(offsets) != len(entries) or len(set(offsets)) != len(offsets):
        raise ValueError("Invalid central-directory offsets")
    after = dict(zip(offsets, offsets[1:]+[index["directory_offset"]]))
    selected = [row for frame, rows in manifest["frames"] if frame in eligible for row in rows if row[0]=="label"]
    if len(selected)!=len(eligible) or len({r[1] for r in selected})!=len(eligible):
        raise ValueError("Expected one label for every frozen eligible frame")
    spans = []
    for _,name,csize,size,crc in selected:
        row=entries[name]
        assert (row["compress_size"],row["file_size"],row["crc32"])==(csize,size,crc)
        start=row["header_offset"]
        # The next local header bounds this member, including variable-length
        # local extras and any data descriptor. Reject unexpected padding.
        stop=after[start]
        if not 30+csize <= stop-start <= csize+4096:
            raise ValueError("Unexpected local header span for "+name)
        spans.append((start,stop,name))
    if individual:
        ranges=[dict(start=start,stop=stop,gap_bytes=0,members=[name])
                for start,stop,name in sorted(spans)]
    else:
        ranges=group(spans,max_gap,max_span)
    return dict(requests=len(ranges), body_bytes=sum(r["stop"]-r["start"] for r in ranges),
                gap_bytes=sum(r["gap_bytes"] for r in ranges),
                peak_group_bytes=max((r["stop"]-r["start"] for r in ranges), default=0),
                compressed_members=sum(row[2] for row in selected),
                unpacked_members=sum(row[3] for row in selected), ranges=ranges)


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("index",type=Path)
    parser.add_argument("manifest",type=Path)
    parser.add_argument("frame_ids",type=Path)
    args=parser.parse_args()
    read=lambda p: json.loads(p.read_text())
    print(json.dumps(plan(read(args.index),read(args.manifest),set(read(args.frame_ids)["eligible"])),indent=2))
