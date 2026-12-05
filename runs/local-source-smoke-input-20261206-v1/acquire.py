"""Stream only the approved input objects and reproduce pilot metadata."""
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from urllib.parse import quote, urlsplit

import requests

REPO = Path(__file__).resolve().parents[2]
PRIVATE = Path.home() / "dsert-build/private-source-smoke-20261206-v1"
REFERENCE = json.loads((REPO / "runs/source-smoke-input/summary.json").read_text())
PILOT_SHA = "b7098079146c92ee6b8001dd1e161fc3ae31975c73cfedaf3e2a250b2b84a674"
MODEL_REV = "04115e7b5a81a006b713c916309034ee2000c959"
CHECKPOINT_SHA = "0f248b0affdc0ff09333bd7c4cc751a2535299abb7491e8acd6340851d7dc034"
SIZE = 1418450503


def report(**fields):
    print(json.dumps(fields, sort_keys=True), flush=True)


def stream(url, dest, size, sha):
    started = time.monotonic()
    digest = hashlib.sha256()
    count = 0
    partial = dest.with_name(dest.name + ".part")
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        with requests.get(url, stream=True, timeout=(10, 30),
                          headers={"Accept-Encoding": "identity"}) as response:
            if response.status_code != 200:
                raise ValueError("HTTP {} from {}".format(response.status_code, urlsplit(response.url).hostname))
            with partial.open("xb") as out:
                for chunk in response.iter_content(262144):
                    if count + len(chunk) > size:
                        raise ValueError("Byte ceiling exceeded")
                    out.write(chunk)
                    digest.update(chunk)
                    count += len(chunk)
        if (count, digest.hexdigest()) != (size, sha):
            raise ValueError("Size or SHA-256 mismatch")
        os.rename(partial, dest)
    finally:
        report(path=str(dest), expected_bytes=size, actual_bytes=count, expected_sha256=sha,
               actual_sha256=digest.hexdigest(), seconds=round(time.monotonic() - started, 3),
               verified=dest.exists() and (count, digest.hexdigest()) == (size, sha))


def intake():
    path = REPO / "scripts/kaggle_intake_probe.py"
    # The unused BeautifulSoup import is for the FRDR functions only.
    source = path.read_text().replace("from bs4 import BeautifulSoup\n", "", 1)
    context = {"__name__": "local_intake"}
    exec(compile(source, str(path), "exec"), context)
    context["WORK"] = PRIVATE
    # source_plan's optional four-byte probe can point at a different frame.
    context["range_probe"] = lambda *_: {"skipped": "metadata only"}
    return context


def frame():
    probe = intake()
    sequence = REFERENCE["sequence"]
    rev, repo = REFERENCE["revision"], REFERENCE["dataset"]
    base = "https://huggingface.co/datasets/" + repo
    split, _, _ = probe["metadata"](base + "/raw/" + rev + "/split/val.txt")
    assert sequence in split.decode().splitlines()
    selected = probe["window"](sequence)
    assert selected["ids"] == list(range(67, 83))
    members = [(p, n) for p, n in selected["files"] if p.endswith("/label.pkl") or Path(p).stem == "0067"]
    assert members == [(r["path"], r["bytes"]) for r in REFERENCE["members"]]
    assert sum(size for _, size in members) == 7572607 and len(members) == 6
    sample = PRIVATE / "sample"
    for item in REFERENCE["members"]:
        name = item["path"]
        stream(base + "/resolve/" + rev + "/" + quote(name), sample / "processed_data" / name,
               item["bytes"], item["sha256"])
    curated_split = sample / "ImageSets/final/val.txt"
    curated_split.parent.mkdir(parents=True, exist_ok=True)
    curated_split.write_text(sequence + "\n")
    (PRIVATE / "upstream-val.txt").write_bytes(split)
    report(stage="frame", status="PASS", total_bytes=7572607, window=selected["ids"],
           upstream_split_sha256=hashlib.sha256(split).hexdigest(), frame=67, revision=rev)


def manifest():
    started = time.monotonic()
    probe = intake()
    result = probe["source_plan"]()
    path = PRIVATE / "pilot_manifest.json"
    check = json.loads(path.read_text())
    windows = [w for w in check["windows"] if w["sequence"] == REFERENCE["sequence"]]
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    report(stage="manifest", seconds=round(time.monotonic() - started, 3), bytes=path.stat().st_size,
           sha256=digest, expected_sha256=PILOT_SHA, sequences=result["sequences"], frames=result["frames"],
           errors=result["errors"], actual_window=windows[0]["ids"] if windows else None)
    assert (path.stat().st_size, digest, result["sequences"], result["frames"]) == (125544, PILOT_SHA, 22, 352)
    assert len(windows) == 1 and windows[0]["ids"] == list(range(67, 83))


def checkpoint():
    stream("https://huggingface.co/HoonheeCho/DSERT-RoLL-3DOD/resolve/" + MODEL_REV + "/checkpoint_epoch_20.pth",
           PRIVATE / "checkpoint_epoch_20.pth", SIZE, CHECKPOINT_SHA)


if __name__ == "__main__":
    try:
        {"frame": frame, "manifest": manifest, "checkpoint": checkpoint}[sys.argv[1]]()
    except Exception as exc:
        response = getattr(exc, "response", None)
        request = getattr(exc, "request", None)
        report(stage=sys.argv[1], error=type(exc).__name__, http=getattr(response, "status_code", None),
               host=urlsplit(getattr(request, "url", "") or "").hostname,
               detail=str(exc) if isinstance(exc, ValueError) and "http" not in str(exc).lower()
               else str(exc) if isinstance(exc, ValueError) and str(exc).startswith("HTTP ") else None)
        sys.exit(1)
