"""Kaggle notebook cell following the pinned intake definitions and plan."""
import os
import subprocess
import sys
import time

import numpy as np

expected = "b7098079146c92ee6b8001dd1e161fc3ae31975c73cfedaf3e2a250b2b84a674"
root = WORK / "sample"
data = root / "processed_data"
validation = set(metadata(f"{HF}/datasets/{DATA}/raw/{REV}/split/val.txt")[0].decode().splitlines())
assert len(windows) == 22 and all(seq in validation for seq, _, _ in windows)
with ThreadPoolExecutor(max_workers=4) as pool:
    chosen = list(pool.map(window, [seq for seq, _, _ in windows]))
for record, (seq, first, last) in zip(chosen, windows):
    assert record["sequence"] == seq and record["ids"] == list(range(first, last + 1))
manifest = {"dataset": DATA, "revision": REV, "seed": 2026, "windows": chosen}
encoded = json.dumps(manifest, separators=(",", ":")).encode()
assert hashlib.sha256(encoded).hexdigest() == expected
members = [entry for w in chosen for entry in w["files"]]
peak = sum(size for _, size in members) + 352 * GRID + RESERVE
assert peak < min(CAP, shutil.disk_usage(WORK).free)
print("PILOT_PLAN", len(members), peak, flush=True)
root.mkdir()
(root / "pilot_manifest.json").write_bytes(encoded)
split = root / "ImageSets/final/val.txt"
split.parent.mkdir(parents=True)
split.write_text("".join(w["sequence"] + "\n" for w in chosen))

def fetch(entry):
    name, size = entry
    dest = data / name
    dest.parent.mkdir(parents=True, exist_ok=True)
    for attempt_no in range(4):
        try:
            with requests.get(f"{HF}/datasets/{DATA}/resolve/{REV}/{quote(name)}",
                              stream=True, timeout=(15, 60)) as response:
                response.raise_for_status()
                with dest.open("wb") as stream:
                    for chunk in response.iter_content(262144):
                        if stream.tell() + len(chunk) > size:
                            raise ValueError("Oversize member " + name)
                        stream.write(chunk)
            if dest.stat().st_size != size:
                raise IOError("Incomplete " + name)
            return
        except (requests.RequestException, IOError):
            if attempt_no == 3:
                raise RuntimeError("Could not fetch " + name) from None
            time.sleep(2 ** attempt_no)

with ThreadPoolExecutor(max_workers=6) as pool:
    for i, _ in enumerate(pool.map(fetch, members), 1):
        if i % 100 == 0:
            print("PILOT_MEMBERS", i, flush=True)
script = metadata("https://raw.githubusercontent.com/Chohoonhee/DSERT-RoLL-3DOD/158d3e1dce94ce804405ffbc2291351231431541/detection/tools/preprocess_event_voxel.py")[0]
assert hashlib.sha1(b"blob " + str(len(script)).encode() + b"\0" + script).hexdigest() == "5d4b29b4c687575bfa2a992ac4223888fca8b402"
converter = Path("/tmp/dsert_pilot_events.py")
converter.write_bytes(script)
subprocess.run([sys.executable, str(converter), "--data-root", str(data), "--side", "L", "--workers", "1"], check=True)
for w in chosen:
    for name, _ in w["files"]:
        raw = data / name
        if raw.parent.name == "rectified_EVENT_L":
            grid = raw.parent.parent / "VOXEL_L" / (raw.stem + ".npz")
            with np.load(grid, allow_pickle=False) as f:
                a = f["voxel"]
                assert a.dtype == np.float32 and a.shape == (5, 704, 1152) and np.isfinite(a).all()
            raw.unlink()
print("PILOT_READY", expected, 352, flush=True)
