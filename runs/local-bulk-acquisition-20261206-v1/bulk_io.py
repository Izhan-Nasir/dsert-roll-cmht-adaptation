"""Budgeted, resumable file and HTTP operations for verified acquisition."""
import hashlib
import json
import os
from pathlib import PurePosixPath
import shutil
import struct
import threading
from urllib.parse import urljoin, urlsplit
import zlib

import requests

LOCAL = struct.Struct("<4s5H3I2H")


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def file_hash(path):
    with path.open('rb') as stream:
        checksum = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1048576), b''):
            checksum.update(chunk)
    return checksum.hexdigest()


def member_path(value):
    path = PurePosixPath(value)
    require(not path.is_absolute() and '..' not in path.parts and '\\' not in value, 'Unsafe member path')
    return path


def atomic(path, data, replace=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.partial')
    with temporary.open('wb') as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    if replace:
        os.replace(str(temporary), str(path))
    else:
        os.link(str(temporary), str(path))
        temporary.unlink()


def put_json(path, obj, replace=False):
    atomic(path, (json.dumps(obj, sort_keys=True, separators=(',', ':')) + '\n').encode(), replace)


def load(path):
    return json.loads(path.read_text())


class Budget:
    def __init__(self, journal, cap):
        self.journal, self.cap = journal, cap
        self.lock = threading.Lock()
        if journal.exists():
            data = load(journal)
            self.total = data['total'] + data['reserved']
        else:
            self.total = 0
        self.reserved = 0
        self.record()

    def record(self):
        put_json(self.journal, dict(total=self.total, reserved=self.reserved), True)

    def reserve(self, count):
        with self.lock:
            require(self.total + self.reserved + count <= self.cap, 'Transfer budget exceeded')
            self.reserved += count
            self.record()

    def settle(self, limit, actual):
        with self.lock:
            self.reserved -= limit
            self.total += actual
            self.record()


def read_http(budget, url, size, ranged=None, metadata=False, post=None, open_http=requests.request):
    # Reserve one extra byte to detect an oversize response. Redirect bodies
    # are bounded and counted separately. Whole archives are rejected at headers.
    limit = size + 1
    headers = {'Accept-Encoding': 'identity'}
    if ranged:
        start, end, total = ranged
        headers['Range'] = 'bytes={}-{}'.format(start, end-1)
    for _ in range(6):
        require(urlsplit(url).scheme == 'https', 'Unexpected redirect scheme')
        budget.reserve(limit)
        actual = 0
        try:
            with open_http('POST' if post is not None else 'GET', url, json=post, headers=headers,
                           stream=True, allow_redirects=False, timeout=(8, 35)) as response:
                redirect = response.status_code in (301, 302, 303, 307, 308)
                if not redirect:
                    wanted = 206 if ranged else 200
                    require(response.status_code == wanted, 'Unexpected HTTP status {}'.format(response.status_code))
                    if ranged:
                        expected = 'bytes {}-{}/{}'.format(start, end-1, total)
                        require(response.headers.get('Content-Range') == expected, 'Incorrect Content-Range')
                declared = response.headers.get('Content-Length')
                require(response.headers.get('Content-Encoding', 'identity') == 'identity', 'Unexpected encoding')
                bound = min(65536, size) if redirect else size
                if declared is not None:
                    require(0 <= int(declared) <= bound, 'Invalid Content-Length')
                    if not redirect and not metadata:
                        require(int(declared) == size, 'Unexpected Content-Length')
                if hasattr(response.raw, 'enforce_content_length'):
                    response.raw.enforce_content_length = False
                body = bytearray()
                while actual <= bound:
                    chunk = response.raw.read(min(8192, bound+1-actual), decode_content=False)
                    if not chunk:
                        break
                    actual += len(chunk)
                    body.extend(chunk)
                require(actual <= bound, 'Oversized response body')
                if redirect:
                    url = urljoin(url, response.headers['Location'])
                    if response.status_code in (301,302,303):
                        post = None
                else:
                    if not metadata:
                        require(actual == size, 'Interrupted or truncated response')
                    return bytes(body)
        finally:
            budget.settle(limit, actual)
    raise ValueError('Redirect limit exceeded')


def unpack(body, base, entry):
    offset = entry['start']-base
    stop = entry['end_exclusive']-base
    require(0 <= offset < stop <= len(body), 'Member outside response')
    magic, _, flags, method, _, _, crc, csize, size, nlen, elen = LOCAL.unpack_from(body, offset)
    require(magic == b'PK\x03\x04' and flags == entry['flags'] and method == entry['method']
            and not flags & 1, 'Incorrect ZIP local header')
    start = offset+LOCAL.size
    require(body[start:start+nlen].decode('utf-8' if flags & 2048 else 'cp437') == entry['name'],
            'Incorrect ZIP local member name')
    expected = tuple(entry[key] for key in ('crc32','compress_size','file_size'))
    if not flags & 8:
        require((crc,csize,size) == expected, 'Incorrect ZIP local size/CRC')
    crc,csize,size = expected
    data_at = start+nlen+elen
    end = data_at+csize
    require(end <= stop, 'Compressed bytes cross local record')
    if flags & 8:
        descriptor = body[end:stop]
        if descriptor.startswith(b'PK\x07\x08'):
            descriptor = descriptor[4:]
        require(len(descriptor) in (12,20), 'Invalid ZIP descriptor')
        require(struct.unpack('<III' if len(descriptor)==12 else '<IQQ',descriptor)==expected,
                'Incorrect ZIP descriptor size/CRC')
    else:
        require(end == stop, 'Unexpected gap after ZIP member')
    packed = body[data_at:end]
    require(method in (0,8), 'Unsupported compression')
    if method == 8:
        inflater = zlib.decompressobj(-15)
        data = inflater.decompress(packed,size+1)
        require(inflater.eof and not inflater.unconsumed_tail and not inflater.unused_data, 'Invalid deflate')
    else:
        data = packed
    require(len(data)==size and zlib.crc32(data)==crc, 'Member size or CRC mismatch')
    return data


def verify_file(path, receipt):
    require(path.is_file() and not path.is_symlink() and path.stat().st_size == receipt['size']
            and file_hash(path) == receipt['sha256'], 'File SHA-256/size mismatch: {}'.format(path.name))


def storage_check(root, predicted, limit, floor, d_path='/mnt/d'):
    require(predicted <= limit, 'Shard storage budget exceeded')
    wsl, windows = shutil.disk_usage(str(root)).free, shutil.disk_usage(d_path).free
    require(min(wsl, windows) >= floor, 'Physical disk floor breached')
    return {'wsl_free':wsl, 'windows_d_free':windows}


def manifest(path, expected):
    require(file_hash(path) == expected, 'Manifest SHA-256 mismatch')
    return load(path)


def verify_complete(root, expected_plan):
    receipt = load(root/'complete.json')
    require(receipt['plan_sha256'] == expected_plan and not ((root/'complete.json').stat().st_mode & 0o222),
            'Invalid immutable completed shard receipt')
    for name, record in receipt['files'].items():
        verify_file(root/member_path(name),record)
    return receipt
