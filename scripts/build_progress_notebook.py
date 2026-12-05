"""Build a self-contained private Kaggle backup of a committed project revision.

Run from the project checkout. The generated notebook goes to stdout for
save_notebook. Study inputs and training states live in their own Kaggle outputs.
"""
import base64
import hashlib
import json
import subprocess
import sys
from textwrap import dedent


def git(*args):
    return subprocess.check_output(["git", *args])


def build(revision):
    commit = git("rev-parse", "--verify", f"{revision}^{{commit}}").decode().strip()
    tree = git("ls-tree", "-rlz", commit).split(b"\0")
    total = 0
    for entry in filter(None, tree):
        metadata, path = entry.split(b"\t", 1)
        mode, kind, _, size = metadata.split()
        if kind != b"blob" or mode not in (b"100644", b"100755"):
            raise ValueError(f"Review non-file backup entry: {path!r}")
        total += int(size)
    if total > 5_000_000:
        raise ValueError("Project snapshot exceeds 5 MB; review the tracked files")
    archive = git("archive", "--format=zip", commit)
    checksum = hashlib.sha256(archive).hexdigest()
    source = [
        "import base64, hashlib, io, json, zipfile",
        "from pathlib import Path",
        "",
        f"commit = {commit!r}",
        f"expected = {checksum!r}",
        f"payload = base64.b64decode({base64.b64encode(archive).decode()!r})",
        dedent("""
            if hashlib.sha256(payload).hexdigest() != expected:
                raise ValueError("Project archive checksum mismatch")
            with zipfile.ZipFile(io.BytesIO(payload)) as snapshot:
                if snapshot.testzip() is not None:
                    raise ValueError("Unreadable file in project archive")
                files = sorted(item.filename for item in snapshot.infolist() if not item.is_dir())
            output = Path("/kaggle/working")
            name = f"project-{commit[:12]}.zip"
            (output / name).write_bytes(payload)
            result = {"commit": commit, "archive": name, "sha256": expected,
                      "bytes": len(payload), "files": files}
            (output / "snapshot.json").write_text(json.dumps(result, indent=2))
            print("PROGRESS_SNAPSHOT " + json.dumps(result), flush=True)
        """).strip(),
    ]
    return {"nbformat": 4, "nbformat_minor": 5,
            "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3",
                                        "language": "python"}},
            "cells": [{"cell_type": "code", "id": "verify-and-save", "metadata": {},
                       "execution_count": None, "outputs": [],
                       "source": ("\n".join(source) + "\n").splitlines(keepends=True)}]}


if __name__ == "__main__":
    print(json.dumps(build(sys.argv[1] if len(sys.argv) > 1 else "HEAD")))
