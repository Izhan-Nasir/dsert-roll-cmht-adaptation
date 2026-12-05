"""Acquire only the validated pilot's 22 sequence annotation files."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha1, sha256
import json
from pathlib import Path
import re
import sys
from threading import Lock
from time import monotonic
from urllib.parse import quote

import requests

REPO = Path(__file__).resolve().parents[2]
SMOKE = Path.home()/"dsert-build/private-source-smoke-20261206-v1"
PRIVATE = Path.home()/"dsert-build/private-source-annotation-contract-20261206-v1"
CAP = 32000000
meter = {"body_bytes": 0, "reserved": 0}
lock = Lock()
HF = "https://huggingface.co"


def body(url, maximum, expected_size=None):
    with lock:
        if meter["reserved"]+maximum > CAP:
            raise ValueError("Transfer cap would be exceeded")
        meter["reserved"]+=maximum
    with requests.get(url,stream=True,timeout=(6,20),headers={"Accept-Encoding":"identity"}) as response:
        if response.status_code!=200:
            raise ValueError("Unexpected HTTP status "+str(response.status_code))
        declared=response.headers.get("Content-Length")
        if declared and (int(declared)>maximum or
                         expected_size is not None and int(declared)!=expected_size):
            raise ValueError("Unexpected declared size")
        result=bytearray()
        for chunk in response.iter_content(65536):
            with lock:
                meter["body_bytes"]+=len(chunk)
            if len(result)+len(chunk)>maximum:
                raise ValueError("Response exceeds file bound")
            result.extend(chunk)
    return bytes(result)


def run():
    started=monotonic()
    raw=(SMOKE/"pilot_manifest.json").read_bytes()
    assert len(raw)==125544 and sha256(raw).hexdigest()=="b7098079146c92ee6b8001dd1e161fc3ae31975c73cfedaf3e2a250b2b84a674"
    manifest=json.loads(raw)
    revision=manifest["revision"]
    repo=manifest["dataset"]
    windows=manifest["windows"]
    assert revision=="a8e1162b1cc5c95e50ff2020d206af965758ddef" and repo=="jeongyh98/DSERT-RoLL"
    assert len(windows)==22 and sum(len(w["ids"]) for w in windows)==352
    assert len({w["sequence"] for w in windows})==22
    members=[next((name,size) for name,size in w["files"] if name==w["sequence"]+"/label.pkl") for w in windows]
    assert sum(size for _,size in members)+22*65536 < CAP
    historic=json.loads((REPO/"runs/source-smoke-input/summary.json").read_text())
    reused=next(row for row in historic["members"] if row["path"].endswith("/label.pkl"))
    PRIVATE.mkdir(mode=0o700)
    split=(SMOKE/"upstream-val.txt").read_bytes()
    assert all(w["sequence"] in split.decode().splitlines() for w in windows)
    (PRIVATE/"validation.txt").write_bytes(split)
    def acquire(member):
        name,size=member
        t=monotonic()
        try:
            if name==reused["path"]:
                data=(SMOKE/"sample/processed_data"/name).read_bytes()
                assert sha256(data).hexdigest()==reused["sha256"]
                mode="historical_verified_reuse"
                identity=reused["sha256"]
            else:
                tree=HF+"/api/datasets/"+repo+"/tree/"+revision+"/"+quote(name.rsplit("/",1)[0])+"?recursive=false"
                items=json.loads(body(tree,65536))
                meta=next(item for item in items if item["path"]==name and item["type"]=="file")
                assert meta["size"]==size
                data=body(HF+"/datasets/"+repo+"/resolve/"+revision+"/"+quote(name),size,size)
                lfs=meta.get("lfs") or {}
                if lfs:
                    identity=lfs["oid"]
                    assert sha256(data).hexdigest()==identity
                    mode="verified_release_lfs_sha256"
                else:
                    identity=meta["oid"]
                    assert re.fullmatch("[a-f0-9]{40}",identity)
                    git_bytes=b"blob "+str(len(data)).encode()+b"\0"+data
                    assert sha1(git_bytes).hexdigest()==identity
                    mode="verified_release_git_blob_sha1"
            assert len(data)==size
            target=PRIVATE/"labels"/name
            target.parent.mkdir(parents=True,exist_ok=True)
            with target.open("xb") as out:
                out.write(data)
            return dict(path=name,bytes=size,sha256=sha256(data).hexdigest(),release_identity=identity,verification=mode,
                        seconds=round(monotonic()-t,3),status="PASS")
        except Exception as exc:
            return dict(path=name,status="FAIL",error=type(exc).__name__,
                        detail=str(exc) if type(exc) is ValueError and "http" not in str(exc).lower() else None)
    with ThreadPoolExecutor(max_workers=2) as worker:
        results=list(worker.map(acquire,members))
    for result in results:
        print(json.dumps(result,sort_keys=True),flush=True)
    print(json.dumps(dict(body_bytes=meter["body_bytes"],reused_bytes=reused["bytes"],
                          expected_annotation_bytes=sum(size for _,size in members),
                          elapsed_seconds=round(monotonic()-started,3)),sort_keys=True),flush=True)
    return all(row["status"]=="PASS" for row in results)


if __name__=="__main__":
    sys.exit(0 if run() else 1)
