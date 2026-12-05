"""Verify CMHT ZIP directories without opening a single archive member."""
import json
import hashlib
import io
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Lock
from time import monotonic
from urllib.parse import quote, urljoin, urlsplit
import zipfile

import requests

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(REPO/"scripts"))
from kaggle_cmht_audit import ARCHIVES, MAC, SHARE, member_index, storage_plan
from kaggle_cmht_probe import RemoteZIP

CAP = 32_000_000
base = Path.home()/"dsert-build/private-cmht-geometry-20261206-v1"
out = Path.home()/"dsert-build/private-cmht-index-20261206-v1"
receipts = json.loads((REPO/"runs/local-cmht-geometry-20261206-v1/manifest-summary.json").read_text())["drives"]
reserved = 0
guard = Lock()


class DirectoryReader(RemoteZIP):
    def __init__(self, url, size):
        super().__init__(url,size)
        self.requests = []
        self.session = requests.Session()

    def close(self):
        self.session.close()
        super().close()

    def read(self,n=-1):
        global reserved
        n = self.size-self.pos if n<0 else min(n,self.size-self.pos)
        if n <= 0:
            return b""
        with guard:
            if reserved+n > CAP:
                raise ValueError("Cumulative index response-body budget would be exceeded")
            reserved += n  # Keep reservations charged even if a response fails.
        start,end = self.pos,self.pos+n-1
        expected = "bytes {}-{}/{}".format(start,end,self.size)
        request = dict(start=start,end=end,bytes=0,statuses=[],hosts=[])
        self.requests.append(request)
        url=self.url
        started=monotonic()
        try:
            for _ in range(6):
                request["hosts"].append(urlsplit(url).hostname)
                with self.session.get(url,headers={"Range":"bytes={}-{}".format(start,end),
                        "Accept-Encoding":"identity"},allow_redirects=False,stream=True,timeout=(5,15)) as res:
                    request["statuses"].append(res.status_code)
                    if res.is_redirect:
                        url=urljoin(url,res.headers["Location"])
                        if urlsplit(url).scheme!="https":
                            raise ValueError("Non-HTTPS redirect")
                        continue
                    if (res.status_code!=206 or res.headers.get("Content-Range")!=expected
                            or int(res.headers.get("Content-Length",n))!=n
                            or res.headers.get("Content-Encoding","identity")!="identity"):
                        raise ValueError("Invalid range response")
                    body=bytearray()
                    while len(body)<n:
                        chunk=res.raw.read(min(65536,n-len(body)))
                        if not chunk:
                            raise ValueError("Short range response")
                        body.extend(chunk)
                        self.transferred+=len(chunk)
                        request["bytes"]+=len(chunk)
                    self.pos+=n
                    request["content_range"]=expected
                    return bytes(body)
            raise ValueError("Too many redirects")
        finally:
            request["seconds"]=round(monotonic()-started,3)


def acquire(drive):
    name,size=ARCHIVES[drive]
    reader=DirectoryReader(MAC+"/d/"+SHARE+"/files/?p="+quote("/"+name,safe="")+"&dl=1",size)
    record=dict(drive=drive,archive=name,archive_bytes=size)
    try:
        with zipfile.ZipFile(reader) as archive:
            by_path,streams=member_index(archive)
            ids=sorted(streams["label"])
            shards,manifest,shared=storage_plan(by_path,streams,ids)
            serial=json.dumps(dict(archive=name,archive_bytes=size,frames=manifest,shared_metadata=shared),
                              separators=(",",":")).encode()
            digest=hashlib.sha256(serial).hexdigest()
            expected=(base/drive/"manifest.json").read_bytes()
            if serial!=expected or digest!=receipts[drive]["manifest_sha256"]:
                raise ValueError("Central-directory manifest mismatch")
            eligible=sorted(set.intersection(*(set(stream) for stream in streams.values())))
            frozen=json.loads((base/drive/"frame-ids.json").read_text())
            exclusions={str(idx):["missing_"+key for key,value in streams.items() if idx not in value]
                        for idx in ids if idx not in eligible}
            if (eligible,ids,exclusions)!=(frozen["eligible"],frozen["labeled"],frozen["exclusions"]):
                raise ValueError("Frozen frame population mismatch")
            members=[dict(name=entry.filename,header_offset=entry.header_offset,
                          compress_size=entry.compress_size,file_size=entry.file_size,
                          crc32=entry.CRC,method=entry.compress_type,flags=entry.flag_bits,
                          is_directory=entry.is_dir()) for entry in archive.infolist()]
            offsets=[member["header_offset"] for member in members]
            if len(set(offsets))!=len(offsets) or min(offsets)<0 or max(offsets)>=archive.start_dir:
                raise ValueError("Invalid central-directory local header offsets")
            if any(request["start"]<archive.start_dir for request in reader.requests):
                raise ValueError("Unexpected read before central directory")
            selected=[m for m in members if m["name"] in {streams["label"][idx].filename for idx in eligible}]
            if len(selected)!=len(eligible) or any(m["method"] not in (0,8) or m["flags"]&1 for m in selected):
                raise ValueError("Unsupported eligible label member encoding")
            index=dict(archive=name,archive_bytes=size,directory_offset=archive.start_dir,members=members,
                       manifest_sha256=digest,eligible=len(eligible),excluded=exclusions)
            with (out/(drive+".json")).open("x") as file:
                json.dump(index,file,separators=(",",":"))
            record.update(status="PASS",manifest_sha256=digest,members=len(members),
                          file_members=len(by_path),labels=len(ids),eligible=len(eligible),excluded=exclusions,
                          central_directory_offset=archive.start_dir,
                          eligible_deflated_count=sum(m["method"]==8 for m in selected),
                          eligible_descriptor_count=sum(bool(m["flags"]&8) for m in selected))
    except Exception as exc:
        record.update(status="FAIL",error=type(exc).__name__)
        if isinstance(exc,ValueError):
            record["detail"]=str(exc)
    finally:
        record.update(bytes=reader.transferred,ranges=reader.requests)
        reader.close()
    return record


if __name__=="__main__":
    started=monotonic()
    out.mkdir(mode=0o700)
    with ThreadPoolExecutor(max_workers=2) as pool:
        reports=list(pool.map(acquire,ARCHIVES))
    for report in reports:
        print(json.dumps(report,sort_keys=True),flush=True)
    print(json.dumps(dict(index_body_bytes=sum(r["bytes"] for r in reports),
                          range_requests=sum(len(r["ranges"]) for r in reports),
                          actual_http_requests=sum(len(v["statuses"]) for r in reports for v in r["ranges"]),
                          seconds=round(monotonic()-started,3),response_body_cap=CAP)),flush=True)
    sys.exit(0 if all(r["status"]=="PASS" for r in reports) else 1)
