"""Future approved label-only acquisition from a reviewed private range plan."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath
import struct
import zlib

from kaggle_cmht_probe import RemoteZIP
from kaggle_intake_probe import MAC, SHARE
from urllib.parse import quote

HEADER = struct.Struct("<4s5H3I2H")


def unpack_label(body, relative, entry):
    magic, _, flags, method, _, _, local_crc, local_csize, local_size, nlen, elen = HEADER.unpack_from(body,relative)
    if magic != b"PK\x03\x04" or flags != entry["flags"] or method != entry["method"] or flags & 1:
        raise ValueError("Unexpected local header")
    start = relative + HEADER.size
    name = body[start:start+nlen].decode("utf-8" if flags & 0x800 else "cp437")
    if name != entry["name"] or PurePosixPath(name).parent.name != "label" or not name.endswith(".json"):
        raise ValueError("Unapproved local member")
    size, csize, crc = (entry[k] for k in ("file_size","compress_size","crc32"))
    if not flags & 8 and (local_size,local_csize,local_crc) != (size,csize,crc):
        raise ValueError("Central and local size/CRC mismatch")
    pos = start+nlen+elen
    if pos+csize > len(body):
        raise ValueError("Member crosses planned range")
    packed=body[pos:pos+csize]
    if method == 0:
        data=packed
    elif method == 8:
        inflater=zlib.decompressobj(-15)
        data=inflater.decompress(packed,size+1)
        if not inflater.eof or inflater.unconsumed_tail or inflater.unused_data:
            raise ValueError("Invalid or oversized deflate stream")
    else:
        raise ValueError("Unsupported method")
    if len(data)!=size or zlib.crc32(data)!=crc:
        raise ValueError("Unpacked size or CRC mismatch")
    json.loads(data)
    return data


def extract(drive, spec, indexes, destination):
    index=json.loads((indexes/(drive+".json")).read_text())
    if spec["archive"]!=index["archive"] or spec["archive_bytes"]!=index["archive_bytes"]:
        raise ValueError("Reviewed plan/archive mismatch")
    url=MAC+"/d/"+SHARE+"/files/?p="+quote("/"+index["archive"],safe="")+"&dl=1"
    table={m["name"]:m for m in index["members"]}
    root=destination/drive
    root.mkdir()
    with RemoteZIP(url,index["archive_bytes"]) as reader, (root/"receipts.jsonl").open("x") as journal:
        for group in spec["ranges"]:
            start,stop=group["start"],group["stop"]
            reader.seek(start)
            body=reader.read(stop-start)
            for name in group["members"]:
                member=table[name]
                data=unpack_label(body,member["header_offset"]-start,member)
                with (root/PurePosixPath(name).name).open("xb") as target:
                    target.write(data)
                journal.write(json.dumps(dict(member=name,bytes=len(data),crc32=member["crc32"],
                                              sha256=sha256(data).hexdigest()))+"\n")
                journal.flush()
        if reader.transferred!=spec["body_bytes"]:
            raise ValueError("Unexpected transfer size")
    return drive,reader.transferred


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("reviewed_plan",type=Path)
    parser.add_argument("private_indexes",type=Path)
    parser.add_argument("private_destination",type=Path)
    parser.add_argument("--approved-body-cap",required=True,type=int)
    args=parser.parse_args()
    plan=json.loads(args.reviewed_plan.read_text())
    drives=plan["drives"]
    payload=sum(spec["body_bytes"] for spec in drives.values())
    if payload+plan["already_transferred_index_bytes"]>args.approved_body_cap:
        parser.error("Reviewed plan exceeds the approved cumulative cap")
    for drive,spec in drives.items():
        names=[name for group in spec["ranges"] for name in group["members"]]
        if (len(names)!=len(set(names)) or len(names)!=spec["eligible"]
                or spec["body_bytes"]!=sum(g["stop"]-g["start"] for g in spec["ranges"])
                or any(g["stop"]-g["start"]>1048576 or g["stop"]<=g["start"] for g in spec["ranges"])):
            parser.error("Invalid reviewed range plan for "+drive)
        index=json.loads((args.private_indexes/(drive+".json")).read_text())
        from plan_cmht_label_ranges import plan as recompute
        frozen=Path.home()/"dsert-build/private-cmht-geometry-20261206-v1"/drive
        manifest_bytes=(frozen/"manifest.json").read_bytes()
        if sha256(manifest_bytes).hexdigest()!=index["manifest_sha256"]:
            parser.error("Frozen manifest changed")
        eligible=set(json.loads((frozen/"frame-ids.json").read_text())["eligible"])
        checked=recompute(index,json.loads(manifest_bytes),eligible,max_gap=plan["max_gap"],
                          max_span=plan["max_span"])
        if checked["ranges"]!=spec["ranges"] or len(eligible)!=spec["eligible"]:
            parser.error("Plan does not correspond exactly to eligible members")
    args.private_destination.mkdir(mode=0o700)
    with ThreadPoolExecutor(max_workers=2) as pool:
        for drive, n in pool.map(lambda drive:extract(drive,drives[drive],args.private_indexes,args.private_destination),drives):
            print(drive,n,flush=True)
