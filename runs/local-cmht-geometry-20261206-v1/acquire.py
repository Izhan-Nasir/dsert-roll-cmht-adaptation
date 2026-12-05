"""Recover audit manifests and stream only approved sample ZIP members."""
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re
import sys
from time import monotonic
from urllib.parse import quote, urlsplit
import zipfile

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts"))
import kaggle_cmht_audit as upstream
import requests

OUT = Path.home() / "dsert-build/private-cmht-geometry-20261206-v1"
EXPECTED = {
    "dusk_clear_0": ("3168c048293969f0271d44d02cbe60782d66fa8c7d70a5b1c574a60b0545dcaa", 3377, [90,3064,4928]),
    "night_rain_0": ("c225f8b7ad50ff2d028b503a8e7e084db7b90d67604814c14ba57aab4b6c9bed", 3108, [0,1878,4576]),
    "night_rain_1": ("d51b633ff605000abdb5846528cd2cb95f89ea9c24f2e1f2d8b5400cdde4b6f1", 1864, [0,952,2047]),
    "night_rain_2": ("f64ec3031d8dda18699a82dfb4c513de12a6479ee81fda1fe446118518abed2c", 647, [0,326,668]),
}


def acquire(drive):
    started = monotonic()
    filename, size = upstream.ARCHIVES[drive]
    url = upstream.MAC + "/d/" + upstream.SHARE + "/files/?p=" + quote("/" + filename, safe="") + "&dl=1"
    reader = upstream.RemoteZIP(url, size)
    result = dict(drive=drive, archive=filename, archive_bytes=size)
    directory = OUT / drive
    directory.mkdir()
    try:
        with zipfile.ZipFile(reader) as archive:
            by_path, streams = upstream.member_index(archive)
            ids = sorted(streams["label"])
            shards, manifest, shared = upstream.storage_plan(by_path, streams, ids)
            data = json.dumps({"archive": filename, "archive_bytes": size, "frames": manifest,
                               "shared_metadata": shared}, separators=(",", ":")).encode()
            digest = hashlib.sha256(data).hexdigest()
            (directory / "manifest.json").write_bytes(data)
            eligible = sorted(set.intersection(*(set(table) for table in streams.values())))
            exclusions = {str(idx): ["missing_" + key for key, table in streams.items() if idx not in table]
                          for idx in ids if idx not in eligible}
            expected_sha, count, samples = EXPECTED[drive]
            result.update(manifest_sha256=digest, manifest_bytes=len(data), labels=len(ids),
                          eligible=len(eligible), exclusions=exclusions, samples=samples, shards=shards,
                          label_compressed_bytes=sum(streams["label"][i].compress_size for i in eligible),
                          label_unpacked_bytes=sum(streams["label"][i].file_size for i in eligible),
                          archive_unpacked_bytes=sum(entry.file_size for entry in by_path.values()),
                          metadata_members=sorted(key for key in by_path if
                              "timestamp" in key.lower() or "readme" in key.lower() or key.startswith("calib/")))
            if digest != expected_sha or len(eligible) != count:
                raise ValueError("Manifest receipt mismatch")
            assert samples == [ids[0], ids[len(ids) // 2], ids[-1]]
            assert set(samples).issubset(eligible)
            (directory / "frame-ids.json").write_text(json.dumps(dict(labeled=ids, eligible=eligible, exclusions=exclusions)))
            entries = {entry.filename for table in streams.values() for i, entry in table.items() if i in samples}
            entries.update(entry[0] for entry in shared)
            sizes = [archive.getinfo(name).file_size for name in entries]
            if sum(sizes) > 200_000_000 or max(sizes) > 20_000_000:
                raise ValueError("Approved sample members exceed working budget")
            members = []
            for name in sorted(entries):
                entry = archive.getinfo(name)
                relative = Path(name).parts[1:]
                if not relative or ".." in relative:
                    raise ValueError("Unsafe member name")
                destination = directory.joinpath("raw", *relative)
                destination.parent.mkdir(parents=True, exist_ok=True)
                blob = archive.read(entry)  # zipfile validates the recorded ZIP CRC.
                if len(blob) != entry.file_size:
                    raise ValueError("Unpacked size mismatch")
                with destination.open("xb") as file:
                    file.write(blob)
                members.append(dict(path="/".join(relative), bytes=len(blob), zip_crc32="{:08x}".format(entry.CRC),
                                    sha256=hashlib.sha256(blob).hexdigest()))
            result["members"] = members
            result["status"] = "PASS"
    except Exception as exc:
        result.update(status="FAIL", error=type(exc).__name__)
        if isinstance(exc, ValueError) and re.match(r"^(Expected an exact HTTP range|ZIP directory|Manifest receipt|Approved sample|Truncated ZIP)", str(exc)):
            result["detail"] = str(exc)
        if isinstance(exc, requests.RequestException):
            result["host"] = urlsplit(getattr(exc.request, "url", "") or "").hostname
    result.update(network_bytes=reader.transferred, seconds=round(monotonic()-started, 3))
    print(json.dumps(result, sort_keys=True), flush=True)
    return result


if __name__ == "__main__":
    drives = sys.argv[1:] or list(EXPECTED)
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(acquire, drives))
    sys.exit(0 if all(row["status"] == "PASS" for row in results) else 1)
