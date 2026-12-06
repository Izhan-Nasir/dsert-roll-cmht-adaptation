"""Stream selected adjacent ZIP records from MacDrive into a private Kaggle shard."""
import hashlib
import io
import json
import shutil
import struct
import time
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote

import requests
from kaggle_cmht_audit import ARCHIVES, MAC, SHARE, WORK, RemoteZIP, member_index, storage_plan


def read_range(url, start, end, total):
    for attempt in range(4):
        try:
            with requests.get(url, headers={"Range": "bytes={}-{}".format(start, end - 1),
                                            "Accept-Encoding": "identity"},
                              timeout=(15, 90), stream=True) as response:
                expected = "bytes {}-{}/{}".format(start, end - 1, total)
                if response.status_code != 206 or response.headers.get("Content-Range") != expected:
                    raise IOError("Unexpected HTTP range response ({})".format(response.status_code))
                data = response.raw.read(end - start)
                if len(data) != end - start:
                    raise IOError("Truncated range")
                return data
        except (IOError, requests.RequestException):
            if attempt == 3:
                raise RuntimeError("Failed archive range {}..{}".format(start, end)) from None
            time.sleep(2 ** attempt)


def stage(drive, group_number, expected):
    filename, total = ARCHIVES[drive]
    url = f"{MAC}/d/{SHARE}/files/?p={quote('/'+filename,safe='')}&dl=1"
    with zipfile.ZipFile(RemoteZIP(url, total)) as remote:
        paths, streams = member_index(remote)
        ids = sorted(set.intersection(*(set(s) for s in streams.values())))
        if len(ids) != expected["eligible"]:
            raise ValueError("Changed eligible frame set")
        if drive != "dusk_clear_0":
            del streams["radar"]
        groups, _, metadata = storage_plan(paths, streams, ids)
        group = groups[group_number]
        if group != expected["raw_groups"][group_number]:
            raise ValueError("Archive staging plan changed")
        ids = [i for i in ids if group["first"] <= i <= group["last"]]
        wanted = {s[i].filename for s in streams.values() for i in ids}
        wanted.update(name for name, _, _ in metadata)
        entries = sorted(remote.infolist(), key=lambda entry: entry.header_offset)
        directory_offset = remote.start_dir
    free = shutil.disk_usage(WORK).free
    if group["peak_bound"] > min(8_000_000_000, free):
        raise ValueError("Insufficient staging space")
    # End each range before any unselected member; include local headers and descriptors.
    blocks = []
    for i, entry in enumerate(entries):
        if entry.filename not in wanted:
            continue
        start = entry.header_offset
        end = entries[i+1].header_offset if i+1 < len(entries) else directory_offset
        if end <= start or end-start > 16_000_000:
            raise ValueError("Unexpected ZIP record size")
        if blocks and blocks[-1][1] == start and end-blocks[-1][0] <= 12_000_000:
            blocks[-1][1] = end
            blocks[-1][2].append(entry)
        else:
            blocks.append([start, end, [entry]])
    name = f"{drive}-{group_number+1}"
    partial = WORK / (name + ".partial")
    written = 0
    with ThreadPoolExecutor(max_workers=4) as pool, zipfile.ZipFile(
            partial, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as dest:
        for batch in range(0, len(blocks), 4):
            chunk = blocks[batch:batch+4]
            jobs = [pool.submit(read_range, url, start, end, total) for start, end, _ in chunk]
            for (start, _, members), job in zip(chunk, jobs):
                buf = job.result()
                for e in members:
                    offset = e.header_offset - start
                    if buf[offset:offset+4] != b"PK\x03\x04":
                        raise ValueError("Invalid member header")
                    n, extra = struct.unpack_from("<HH", buf, offset+26)
                    body = offset+30+n+extra
                    payload = buf[body:body+e.compress_size]
                    if e.compress_type == zipfile.ZIP_DEFLATED:
                        payload = zlib.decompress(payload, -15)
                    elif e.compress_type != zipfile.ZIP_STORED:
                        raise ValueError("Unsupported archive compression")
                    if len(payload) != e.file_size or zlib.crc32(payload) != e.CRC:
                        raise ValueError("Failed member CRC: " + e.filename)
                    dest.writestr(e.filename, payload)
                    written += 1
            if batch % 100 == 0:
                print("STAGED_MEMBERS", name, written, len(wanted), flush=True)
    if written != len(wanted):
        raise ValueError("Missing selected members")
    final = partial.with_suffix(".zip")
    partial.rename(final)
    digest = hashlib.sha256()
    with final.open("rb") as stream:
        for part in iter(lambda: stream.read(4*1024*1024), b""):
            digest.update(part)
    receipt = dict(drive=drive, archive=filename, group=group_number+1, frame_ids=ids,
                   frames=len(ids), members=written, bytes=final.stat().st_size, sha256=digest.hexdigest())
    (WORK / "shard.json").write_text(json.dumps(receipt))
    print("CMHT_SHARD", name, len(ids), written, receipt["bytes"], receipt["sha256"], flush=True)
