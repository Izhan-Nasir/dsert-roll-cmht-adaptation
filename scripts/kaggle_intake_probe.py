"""Read-only remote intake probe. Run on Kaggle CPU with internet enabled."""
import hashlib
import json
import random
import re
import shutil
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath
from urllib.parse import quote, urljoin, urlsplit

import requests

WORK = Path("/kaggle/working")
HF = "https://huggingface.co"
DATA = "jeongyh98/DSERT-RoLL"
REV = "a8e1162b1cc5c95e50ff2020d206af965758ddef"
MODEL = "HoonheeCho/DSERT-RoLL-3DOD"
MODEL_REV = "04115e7b5a81a006b713c916309034ee2000c959"
WEIGHT = "checkpoint_epoch_20.pth"
SENSORS = ("LIDAR_LIVOX_Tilted", "RADAR_Tilted", "rectified_crop_RGB_L",
           "rectified_THERMAL_L", "rectified_EVENT_L")
CAP = 8_000_000_000
# Space for one full temporary grid and metadata/filesystem overhead in addition
# to a conservative uncompressed grid allowance for every chosen frame.
GRID = 5 * 704 * 1152 * 4 + 4096
RESERVE = 128_000_000 + GRID
OUTPUT_LIMIT = 20_000_000_000
MAC = "https://macdrive.mcmaster.ca"
SHARE = "2d54f23bc41f48bd9a2d"
DOI = "https://doi.org/10.20383/103.01024"
DRIVES = ["drive_" + name + ".zip" for name in
          ("dusk_clear_0", "night_rain_0", "night_rain_1", "night_rain_2")]


def public_error(exc):
    # Redirects can contain signed URLs. Record type, status and host only.
    resp = getattr(exc, "response", None)
    req = getattr(exc, "request", None)
    return {"error": type(exc).__name__, "status": getattr(resp, "status_code", None),
            "host": urlsplit(getattr(req, "url", "") or "").hostname,
            "detail": str(exc)[:160] if isinstance(exc, ValueError) and "http" not in str(exc) else None}


def metadata(url, limit=4_000_000, params=None):
    with requests.get(url, params=params, stream=True, timeout=(4, 10)) as r:
        r.raise_for_status()
        data = bytearray()
        for part in r.iter_content(32768):
            if len(data) + len(part) > limit:
                raise ValueError("Metadata exceeded the bounded response size")
            data.extend(part)
        return bytes(data), r.url, r.links.get("next", {}).get("url")


def listing(url, paginate=True):
    entries = []
    while url:
        data, _, next_url = metadata(url)
        entries.extend(json.loads(data))
        url = next_url if paginate else None
    return entries


def range_probe(url, spec="bytes=0-3"):
    with requests.get(url, headers={"Range": spec, "Accept-Encoding": "identity"},
                      timeout=(4, 10), stream=True) as r:
        content_range = r.headers.get("Content-Range", "")
        data = r.raw.read(4)
        return {"status": r.status_code, "host": urlsplit(r.url).hostname,
                "range": content_range, "length": r.headers.get("Content-Length"),
                "type": r.headers.get("Content-Type"), "prefix_hex": data.hex()}


def attempt(func, *args):
    try:
        return func(*args)
    except Exception as exc:
        return public_error(exc)


def window(sequence):
    root = f"{HF}/api/datasets/{DATA}/tree/{REV}/{quote(sequence)}?recursive=true&limit=1000"
    rows = listing(root)
    sizes = {r["path"]: r["size"] for r in rows if r["type"] == "file"}
    prefix = sequence + "/"
    by_sensor = {s: {} for s in SENSORS}
    for path, size in sizes.items():
        local = PurePosixPath(path[len(prefix):])
        if len(local.parts) == 2 and local.parent.name in by_sensor and local.stem.isdecimal():
            by_sensor[local.parent.name][int(local.stem)] = (path, size)
    keys = sorted(set.intersection(*(set(d) for d in by_sensor.values())))
    starts = [i for i in range(len(keys) - 15) if keys[i + 15] == keys[i] + 15]
    if not starts:
        return {"sequence": sequence, "reason": "no contiguous 16-frame window shared across five inputs",
                "members": {k: len(v) for k, v in by_sensor.items()}}
    label = prefix + "label.pkl"
    if label not in sizes:
        return {"sequence": sequence, "reason": "label.pkl missing"}
    seed = int.from_bytes(hashlib.sha256(("2026/" + sequence).encode()).digest()[:8], "big")
    i = random.Random(seed).choice(starts)
    ids = keys[i:i + 16]
    files = [by_sensor[s][j] for s in SENSORS for j in ids] + [(label, sizes[label])]
    return {"sequence": sequence, "ids": ids, "files": files,
            "raw": sum(n for _, n in files),
            "per_modality": {s: sum(by_sensor[s][j][1] for j in ids) for s in SENSORS}}


def source_plan():
    b, _, _ = metadata(f"{HF}/datasets/{DATA}/raw/{REV}/split/val.txt")
    seqs = [s.strip() for s in b.decode().splitlines() if s.strip()]
    groups = defaultdict(list)
    for s in sorted(set(seqs)):
        groups[s.split("/")[0]].append(s)
    rng = random.Random(2026)
    for g in sorted(groups):
        rng.shuffle(groups[g])
    ordered = [groups[g][i] for i in range(max(map(len, groups.values())))
               for g in sorted(groups) if i < len(groups[g])]
    picked, issues = [], []
    raw = len(b)
    grid_bytes = 0
    cap = min(CAP, shutil.disk_usage(WORK).free, OUTPUT_LIMIT)
    with ThreadPoolExecutor(max_workers=6) as pool:
        for s, w in zip(ordered, pool.map(lambda seq: attempt(window, seq), ordered)):
            if "raw" not in w:
                issues.append({"sequence": s, **w})
                continue
            inc = GRID * len(w["ids"])
            if raw + w["raw"] + grid_bytes + inc + RESERVE <= cap:
                picked.append(w)
                raw += w["raw"]
                grid_bytes += inc
    manifest = {"dataset": DATA, "revision": REV, "seed": 2026, "windows": picked}
    path = WORK / "pilot_manifest.json"
    path.write_text(json.dumps(manifest, separators=(",", ":")))
    totals = Counter()
    for w in picked:
        totals.update(w["per_modality"])
    sample = {}
    if picked:
        first_path = picked[0]["files"][0][0]
        sample = attempt(range_probe, f"{HF}/datasets/{DATA}/resolve/{REV}/{quote(first_path)}")
    return {"listed": len(seqs), "checked": len(ordered), "errors": issues[:6], "error_count": len(issues),
            "sequences": len(picked), "frames": sum(len(w["ids"]) for w in picked),
            "weather": dict(Counter(w["sequence"].split("/")[0] for w in picked)),
            "files": sum(len(w["files"]) for w in picked) + 1,
            "raw_bytes_including_split": raw, "by_modality": dict(totals), "grid_bound": grid_bytes,
            "peak_bound_with_reserve": raw + grid_bytes + RESERVE, "cap": cap,
            "manifest_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "windows": [[w["sequence"], w["ids"][0], w["ids"][-1]] for w in picked],
            "first_data_object": sample}


def frdr():
    from bs4 import BeautifulSoup

    html, base, _ = metadata(DOI)
    soup = BeautifulSoup(html, "html.parser")
    links = {}
    for a in soup.find_all("a", href=True):
        name = a.get_text(" ", strip=True)
        href = a["href"]
        for drive in DRIVES:
            if drive in name or drive in href:
                target = urljoin(base, href)
                if target.startswith("https://") and href not in ("#", ""):
                    links[drive] = target
    return {"landing": urlsplit(base).hostname, "page": soup.title.get_text(strip=True) if soup.title else None,
            "archive_names_in_html": [n for n in DRIVES if n in html.decode(errors="replace")],
            "ranges": {n: attempt(range_probe, link) for n, link in links.items()},
            "related_links": [urlsplit(urljoin(base, a["href"])).path[:160]
                              for a in soup.find_all("a", href=True)
                              if re.search(r"globus|download|file-manager", a["href"], re.I)][:12]}


def macdrive():
    share_page = f"{MAC}/d/{SHARE}/"
    data = json.loads(metadata(f"{MAC}/api/v2.1/share-links/{SHARE}/dirents/", params={"p": "/"})[0])
    entries = data.get("dirent_list", data.get("dirents", [])) if isinstance(data, dict) else data
    result = {}
    for entry in entries:
        name = entry.get("file_name")
        path = entry.get("file_path")
        if name in DRIVES and path:
            link = share_page + "files/?p=" + quote(path, safe="") + "&dl=1"
            result[name] = {"size": entry.get("size"), "range_probe": attempt(range_probe, link)}
    return {"archives": result}


def weights():
    records = listing(f"{HF}/api/models/{MODEL}/tree/{MODEL_REV}")
    info = next(x for x in records if x["path"] == WEIGHT)
    return {"size": info["size"], "advertised_sha256": info.get("lfs", {}).get("oid"),
            "object": attempt(range_probe, f"{HF}/{MODEL}/resolve/{MODEL_REV}/{WEIGHT}")}


def main():
    if not Path("/kaggle/input").is_dir() or not WORK.is_dir():
        raise RuntimeError("This probe requires a Kaggle notebook")
    usage = shutil.disk_usage(WORK)
    report = {"working_free": usage.free, "working_filesystem_total": usage.total,
              "documented_saved_output_cap": OUTPUT_LIMIT, "cpu_only": True}
    with ThreadPoolExecutor(max_workers=4) as pool:
        jobs = {k: pool.submit(attempt, f) for k, f in
                (("checkpoint", weights), ("frdr", frdr), ("macdrive", macdrive), ("pilot", source_plan))}
        for k, future in jobs.items():
            report[k] = future.result()
    (WORK / "intake_probe.json").write_text(json.dumps(report, indent=2))
    print("INTAKE_REPORT " + json.dumps(report, separators=(",", ":")), flush=True)


if __name__ == "__main__":
    main()
