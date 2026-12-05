"""Check saved private outputs and inspect ZIP directories from the original hosts."""
import hashlib
import io
import json
import os
import re
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath
from urllib.parse import parse_qs, quote, urljoin, urlsplit

import requests
from kaggle_intake_probe import DOI, DRIVES, MAC, SHARE, WORK, attempt, metadata, range_probe


class RemoteZIP(io.RawIOBase):
    """Serve bounded ZIP directory reads from an HTTP server supporting ranges."""

    def __init__(self, url, size):
        self.url, self.size, self.pos, self.transferred = url, size, 0, 0

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        pos = [0, self.pos, self.size][whence] + offset
        if pos < 0:
            raise OSError("invalid seek")
        self.pos = pos
        return self.pos

    def read(self, n=-1):
        n = self.size - self.pos if n < 0 else min(n, self.size - self.pos)
        if n <= 0:
            return b""
        if self.transferred + n > 20_000_000:
            raise ValueError("ZIP directory exceeds per-archive probe budget")
        start, end = self.pos, self.pos + n - 1
        expected = f"bytes {start}-{end}/{self.size}"
        with requests.get(self.url, headers={"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"},
                          timeout=(5, 15), stream=True) as r:
            if r.status_code != 206 or r.headers.get("Content-Range") != expected:
                raise ValueError(f"Expected an exact HTTP range, received status {r.status_code}")
            b = r.raw.read(n)
        if len(b) != n:
            raise ValueError("Truncated ZIP directory range")
        self.transferred += n
        self.pos += n
        return b


def archive(link):
    probe = range_probe(link)
    result = {"probe": probe}
    if probe["status"] != 206 or not re.fullmatch(r"bytes 0-3/\d+", probe["range"]) or probe["prefix_hex"] != "504b0304":
        return result
    size = int(probe["range"].split("/")[-1])
    stream = RemoteZIP(link, size)
    with zipfile.ZipFile(stream) as z:
        files = [f for f in z.infolist() if not f.is_dir()]
        buckets = {}
        for f in files:
            path = PurePosixPath(f.filename)
            folder = str(path.parent)
            b = buckets.setdefault(folder, [0, 0, 0])
            b[0] += 1
            b[1] += f.compress_size
            b[2] += f.file_size
        result.update(zip_bytes=size, members=len(files), uncompressed=sum(f.file_size for f in files),
                      directory_bytes_read=stream.transferred, folders=dict(sorted(buckets.items())[:55]),
                      sample_names=[f.filename for f in files[:6]])
        # Confirm a real member can be read and pass its ZIP CRC on Kaggle.
        small = next((f for f in files if f.filename.lower().endswith(".json") and 0 < f.file_size < 100_000), None)
        if small:
            member = z.read(small)
            json.loads(member)
            result["json_crc_verified"] = [small.filename, len(member)]
        radar = [f for f in files if "/radar/" in f.filename.lower()
                 and f.filename.lower().endswith(".pcd") and not "/calib" in f.filename.lower()]
        result["radar_pcd_files"] = len(radar)
        result["radar_headers"] = []
        for idx in sorted({0, len(radar)//2, len(radar)-1}) if radar else []:
            with z.open(radar[idx]) as f:
                header = f.read(1024).split(b"DATA ")[0].decode("ascii", errors="replace")
            fields = re.search(r"(?m)^FIELDS ([^\\r\\n]+)", header)
            points = re.search(r"(?m)^POINTS (\\d+)", header)
            result["radar_headers"].append({"file":radar[idx].filename,
                "fields":fields.group(1) if fields else None, "points":int(points.group(1)) if points else None})
    return result


def macdrive_archives():
    share = f"{MAC}/d/{SHARE}/"
    data = json.loads(metadata(f"{MAC}/api/v2.1/share-links/{SHARE}/dirents/", params={"p":"/"})[0])
    rows = data.get("dirent_list", data.get("dirents", [])) if isinstance(data, dict) else data
    listing, links = [], {}
    for row in rows:
        name = row.get("file_name") or row.get("folder_name")
        path = row.get("file_path") or row.get("folder_path")
        listing.append({"name":name, "path":path, "size":row.get("size")})
        if (name in DRIVES or name == "drive_night_rain_0_bag.zip") and path:
            links[name] = share + "files/?p=" + quote(path, safe="") + "&dl=1"
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = dict(zip(links, pool.map(lambda s:attempt(archive,s), links.values())))
    return {"listing": listing, "ranges": results}


def frdr_page():
    from bs4 import BeautifulSoup

    body, base, _ = metadata(DOI)
    soup = BeautifulSoup(body, "html.parser")
    public_refs = []
    for a in soup.find_all("a", href=True):
        url = urlsplit(urljoin(base,a["href"]))
        if "globus" in (url.hostname or "") and url.path.endswith("file-manager"):
            qs = parse_qs(url.query)
            public_refs.append({k: v for k,v in qs.items() if k in ("origin_id","origin_path","destination_id","destination_path")})
    lines = [l.strip()[:350] for l in body.decode(errors="replace").splitlines()
             if re.search(r'file[_-]?list|download[_-]?url|globus[_-]?endpoint|data[_-]?uuid|globus[_-]?path|file[_-]?tree|filebrowser|/api/|globus[_-]?collection', l, re.I)
             and not re.search(r'csrf|token|oauth|secret|signature',l,re.I)]
    # FileList constructs HTTP links from this publication's public origin path.
    download_root = urljoin(base, "/repo/files/" + public_refs[0]["origin_path"][0].strip("/") + "/")
    filenames = list(DRIVES) + ["drive_night_rain_0_bag.zip"]
    with ThreadPoolExecutor(max_workers=5) as pool:
        status = dict(zip(filenames, pool.map(lambda name:attempt(range_probe,download_root+name),filenames)))
    return {"page_path": urlsplit(base).path,"published_http_ranges":status,"public_collection":public_refs,
            "public_file_listing_hints":lines[:18]}


def check_mount():
    handle = "izhannasir/dsert-cmht-intake-check-20261205/versions/1"
    root = Path("/kaggle/input")
    candidates = []
    for parent, dirs, files in os.walk(root, followlinks=True):
        if len(Path(parent).parts) - len(root.parts) >= 6:
            dirs.clear()
        if "pilot_manifest.json" in files:
            candidates.append(Path(parent) / "pilot_manifest.json")
    method = "attached input"
    if not candidates:
        import kagglehub
        method = "kagglehub.notebook_output_download"
        try:
            folder = Path(kagglehub.notebook_output_download(handle))
            candidates = list(folder.rglob("pilot_manifest.json"))
        except Exception as exc:
            # Omit URLs or headers from third-party errors.
            msg = re.sub(r"https?://\\S+","[URL]",str(exc))[:300]
            return {"verified":False,"method":method,"error":type(exc).__name__,"detail":msg,
                    "input_roots":[p.name for p in root.iterdir()][:12]}
    for p in candidates:
        expected = json.loads(p.with_name("intake_probe.json").read_text())["pilot"]["manifest_sha256"]
        actual = hashlib.sha256(p.read_bytes()).hexdigest()
        return {"verified":expected==actual,"method":method,"sha256":actual,"bytes":p.stat().st_size}
    return {"verified":False,"reason":"manifest absent","method":method}


def main():
    if not WORK.is_dir() or not Path("/kaggle/input").is_dir():
        raise RuntimeError("This probe requires Kaggle")
    with ThreadPoolExecutor(max_workers=2) as pool:
        mac = pool.submit(attempt,macdrive_archives)
        frdr = pool.submit(attempt,frdr_page)
        report = {"private_output_mount":check_mount(),"macdrive":mac.result(),"frdr":frdr.result()}
    (WORK / "cmht_directory_probe.json").write_text(json.dumps(report,indent=2))
    print("CMHT_REPORT " + json.dumps(report,separators=(",",":")),flush=True)


if __name__ == "__main__":
    main()
