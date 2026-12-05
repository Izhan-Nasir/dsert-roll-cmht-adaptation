"""Offline byte and shard planner. This program makes no network requests."""
import hashlib
import json
import pathlib
import shutil
import sys
import zlib

base = pathlib.Path.home() / 'dsert-build'
output = pathlib.Path(sys.argv[1])
private = base / 'private-source-annotation-contract-20261206-v1'
smoke = base / 'private-source-smoke-20261206-v1'
geometry = base / 'private-cmht-geometry-20261206-v1'
labels = base / 'private-cmht-label-audit-v1'
CAP = 8_000_000_000
RANGE = 8 * 1024**2
SCRATCH = 2 * RANGE + 256_000_000 + 2_000_000
RESERVE = 512_000_000


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + '\n')


def sums(rows):
    return {key: sum(row[key] for row in rows) for key in
            ('raw_bytes', 'converted_increment_bytes', 'event_grid_bytes', 'transfer_bytes', 'reused_raw_bytes')}


def peak(totals):
    return sum(totals[k] for k in ('raw_bytes', 'converted_increment_bytes', 'event_grid_bytes')) + SCRATCH + RESERVE


def verify_existing(path, size, crc):
    if not path.is_file():
        return False
    assert path.stat().st_size == size and zlib.crc32(path.read_bytes()) & 0xffffffff == crc, path
    return True


def shards(rows):
    result = []
    start = 0
    size = 0
    for i, row in enumerate(rows):
        cost = peak(sums([row])) - SCRATCH - RESERVE
        if size + cost + SCRATCH + RESERVE > CAP - 3_000_000:
            assert i > start
            result.append(rows[start:i])
            start, size = i, 0
        size += cost
    if start < len(rows):
        result.append(rows[start:])
    return result


def group(members):
    intervals = []
    for member in sorted(members, key=lambda item: item['start']):
        start, end = member['start'], member['end_exclusive']
        assert 0 < end - start <= RANGE
        if intervals and start == intervals[-1]['end_exclusive'] and end - intervals[-1]['start'] <= RANGE:
            intervals[-1]['end_exclusive'] = end
            intervals[-1]['members'].append(member)
        else:
            intervals.append(dict(start=start, end_exclusive=end, members=[member]))
    return intervals


manifest_path = smoke / 'pilot_manifest.json'
manifest = read(manifest_path)
assert hashlib.sha256(manifest_path.read_bytes()).hexdigest() == 'b7098079146c92ee6b8001dd1e161fc3ae31975c73cfedaf3e2a250b2b84a674'
label_receipts = [json.loads(line) for line in (output.parent / 'acquisition.jsonl').read_text().splitlines()]
verified_labels = {row['path']: row['sha256'] for row in label_receipts if row.get('status') == 'PASS'}
source_receipts = pathlib.Path('runs/local-source-smoke-input-20261206-v1/frame.log')
verified_sample = {row['path']: row['actual_sha256']
                   for row in map(json.loads, [line for line in source_receipts.read_text().splitlines() if line.startswith('{')])
                   if row.get('verified') is True}

source_rows = []
for window in manifest['windows']:
    seq = window['sequence']
    members = []
    for name, size in window['files']:
        known = ((private / 'labels' / name) if name.endswith('/label.pkl')
                 else (smoke / 'sample/processed_data' / name))
        present = known.is_file()
        if present:
            expected = verified_labels[name] if name.endswith('/label.pkl') else verified_sample[str(known)]
            assert known.stat().st_size == size and hashlib.sha256(known.read_bytes()).hexdigest() == expected, name
        members.append(dict(name=name, size=size, reuse=str(known) if present else None))
    raw = sum(m['size'] for m in members)
    reused = sum(m['size'] for m in members if m['reuse'])
    source_rows.append(dict(identity=seq, frame_ids=window['ids'], members=members, raw_bytes=raw,
                            converted_increment_bytes=0, event_grid_bytes=len(window['ids']) * 16_225_000,
                            transfer_bytes=raw-reused, reused_raw_bytes=reused))
assert len(source_rows) == 22 and sum(len(r['frame_ids']) for r in source_rows) == 352
split = smoke / 'sample/ImageSets/final/val.txt'
source_rows[0]['raw_bytes'] += split.stat().st_size
source_rows[0]['reused_raw_bytes'] += split.stat().st_size

records = []
for part in shards(source_rows):
    records.append(dict(dataset='source', rows=part, requests=sum(
        m['reuse'] is None for row in part for m in row['members']), **sums(part)))

excluded_count = 0
for idx in sorted((base / 'private-cmht-index-20261206-v1').glob('*.json')):
    if idx.name.startswith('recommended'):
        continue
    drive = idx.stem
    index = read(idx)
    geom = read(geometry / drive / 'manifest.json')
    assert geom['archive'] == index['archive'] and geom['archive_bytes'] == index['archive_bytes']
    rows = []
    ordered = sorted(index['members'], key=lambda m: m['header_offset'])
    table = {}
    for item, end in zip(ordered, [m['header_offset'] for m in ordered[1:]] + [index['directory_offset']]):
        table[item['name']] = dict(start=item['header_offset'], end_exclusive=end, **item)
    ids = read(geometry / drive / 'frame-ids.json')
    eligible = set(ids['eligible'])
    excluded_count += len(index['excluded'])
    assert len(eligible) == index['eligible']
    prefix = geom['frames'][0][1][0][1].split('/')[0] + '/'
    shared = []
    for name, size, crc in geom['shared_metadata']:
        assert verify_existing(geometry / drive / 'raw' / name[len(prefix):], size, crc), name
        shared.append(dict(name=name, size=size, crc32=crc))
    for frame, entries in geom['frames']:
        if frame not in eligible:
            continue
        raw = converted = reused = 0
        missing = []
        for kind, name, compressed, size, crc in entries:
            if kind == 'radar' and drive.startswith('night'):
                continue
            entry = table[name]
            assert (compressed, size, crc) == (entry['compress_size'], entry['file_size'], entry['crc32'])
            path = (labels / drive / pathlib.Path(name).name if kind == 'label'
                    else geometry / drive / 'raw' / name[len(prefix):])
            present = verify_existing(path, size, crc)
            assert kind != 'label' or present, name
            raw += size
            if present:
                reused += size
            else:
                missing.append(dict(kind=kind, **entry))
            converted += {'lidar': size+256, 'radar': size+256, 'ir': 1_100_000,
                          'rgb': 0, 'label': 4*size+4096}[kind]
        rows.append(dict(identity=frame, selected_members=[name for kind, name, *_ in entries
                         if kind != 'radar' or not drive.startswith('night')],
                         members=missing, raw_bytes=raw, converted_increment_bytes=converted,
                         event_grid_bytes=0, transfer_bytes=0, reused_raw_bytes=reused))
    for part in shards(rows):
        ranges = group([member for row in part for member in row['members']])
        transfer = sum(i['end_exclusive'] - i['start'] for i in ranges)
        payload = sum(m['compress_size'] for interval in ranges for m in interval['members'])
        totals = sums(part)
        totals['transfer_bytes'] = transfer
        totals['raw_bytes'] += sum(x['size'] for x in shared)
        totals['reused_raw_bytes'] += sum(x['size'] for x in shared)
        totals['converted_increment_bytes'] += 2_000_000
        records.append(dict(dataset='target', drive=drive, archive=index['archive'],
                            requests=len(ranges), zip_member_overhead_bytes=transfer-payload,
                            excluded=index['excluded'], shared=shared, ranges=ranges, rows=part, **totals))

public = []
for number, record in enumerate(records, 1):
    record['shard'] = number
    record['peak_bytes'] = peak(record)
    assert record['peak_bytes'] <= CAP
    receipt = private / ('bulk-shard-%02d.json' % number)
    write(receipt, record)
    public.append(dict({k:v for k,v in record.items() if k not in ('ranges','rows','shared','excluded')},
                       frames=sum(len(r.get('frame_ids', [None])) for r in record['rows']),
                       plan_sha256=hashlib.sha256(receipt.read_bytes()).hexdigest()))
assert sum(r['frames'] for r in public if r['dataset']=='target') == 8996 and excluded_count == 17
write(output, dict(shards=public, windows_d_free_bytes=shutil.disk_usage('/mnt/d').free,
                   wsl_free_bytes=shutil.disk_usage(base).free, scratch_bytes=SCRATCH,
                   reserve_bytes=RESERVE, cap_bytes=CAP, range_cap_bytes=RANGE,
                   target_gap_bytes=0))
