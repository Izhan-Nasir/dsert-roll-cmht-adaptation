"""Local, read-only adapter for the verified CMHT geometry sample."""
import csv, io
import ast, json, math, os, re, struct
from prediction_adapter import numeric_npz
from sensor_service import sensor_services, RECEIPT_KEYS
from source_scene import SourceScene
from bulk_catalog import catalog, read_sensor, lidar_display, radar_display, scene, event_slice, voxel_digest
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit, parse_qs

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
ROOT = Path(os.environ.get('DSERT_CMHT_ROOT', str(Path.home() / 'dsert-build/private-cmht-geometry-20261206-v1/verified-products/converted'))).resolve()
SMOKE = Path(os.environ.get('DSERT_SMOKE_ROOT', str(Path.home() / 'dsert-build/private-cmht-geometry-20261206-v1/target-smoke-v1'))).resolve()
SOURCE_SMOKE = Path(os.environ.get('DSERT_SOURCE_SMOKE_ROOT', str(Path.home() / 'dsert-build/private-source-smoke-20261206-v1'))).resolve()
SOURCE_MODE_DIRS = {'S5':'suppression-v1-S5','SE':'suppression-v1-SE-fixture-fix','SER':'suppression-v1-SER-fixture-fix'}
DRIVES = ('dusk_clear_0','night_rain_0','night_rain_1','night_rain_2')
SENSORS = {'rgb':'rectified_crop_RGB_L', 'thermal':'rectified_THERMAL_L', 'lidar':'LIDAR_LIVOX_Tilted', 'radar':'RADAR_Tilted'}

def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))

def file_for(drive, frame, sensor):
    if drive not in DRIVES or not re.fullmatch(r'\d{1,8}', frame) or sensor not in SENSORS: return None
    base = (ROOT / 'processed_data' / drive / SENSORS[sensor]).resolve()
    if not base.is_relative_to(ROOT): return None
    for ext in ('.png','.jpg','.npy'):
        for stem in (frame, frame.zfill(4)):
            p = (base / (stem + ext)).resolve()
            if p.is_relative_to(base) and p.is_file(): return p
    return None

def frames(drive):
    if drive not in DRIVES: return []
    base = ROOT / 'processed_data' / drive / SENSORS['lidar']
    return sorted({str(int(p.stem)) for p in base.glob('*.npy') if p.stem.isdigit()}, key=int)

def points(path, sensor='lidar'):
    # Only the verified converter's little-endian structured float32 layout.
    with path.open('rb') as f:
        if f.read(8) != b'\x93NUMPY\x01\x00': raise ValueError('Unsupported NPY version')
        n = struct.unpack('<H',f.read(2))[0]
        if n > 4096: raise ValueError('Invalid header')
        header = ast.literal_eval(f.read(n).decode('latin1').strip())
        if header['descr'] != [('x','<f4'),('y','<f4'),('z','<f4'),('doppler' if sensor == 'radar' else 'intensity','<f4')] or header['fortran_order']: raise ValueError('Unsupported point layout')
        count = header['shape'][0]
        if count > 2000000 or path.stat().st_size != 10+n+count*16: raise ValueError('Invalid point count')
        stride = max(1, math.ceil(count/20000))
        data = f.read()
    return b''.join(data[i*16:i*16+16] for i in range(0,count,stride))

def metadata(drive, frame):
    if drive not in DRIVES or frame not in frames(drive): raise ValueError('Unknown frame')
    audit = read_json(ROOT/'processed_data'/drive/'corner-audit.json').get(frame, {})
    receipt = SMOKE/drive/'verified-target-forward.json'
    smoke = read_json(receipt) if receipt.is_file() else None
    if smoke and (str(smoke.get('original_frame')) != frame or smoke.get('drive') != drive
                  or smoke.get('detector_executed') is not True or smoke.get('state_unchanged') is not True
                  or smoke.get('flags') != {'suppress_event': True, 'suppress_radar': drive != 'dusk_clear_0'}):
        smoke = None
    services=sensor_services(drive,frame,{s:file_for(drive,frame,s) for s in SENSORS},smoke)
    return {'sensor_services':services,'drive':drive,'frame':frame,'models': ['frozen-target'] if smoke and not any(s['base']['verification']=='failed' for s in services['services']) else [],'sensors':{s:bool(file_for(drive,frame,s)) for s in SENSORS},'event':False,'yaw_boxes':audit.get('yaw_boxes',[]),'yaw_corners':audit.get('yaw_corners',[]),'smoke':smoke}

SOURCE_SCENE = SourceScene(SOURCE_SMOKE, REPO)

BULK_ROOT = Path(os.environ.get('DSERT_BULK_ROOT', Path.home()/'dsert-build/private-bulk-acquisition-20261206-v1')).resolve()
@lru_cache(maxsize=1)
def cached_catalog(root, signature):
    return catalog(root)

def sealed_frames(root):
    signature = tuple((str(path), path.stat().st_mtime_ns, path.stat().st_size)
                      for path in sorted(root.glob('shard-*/complete.json')))
    return cached_catalog(root, signature)


def source_recording(mode):
    if mode not in SOURCE_MODE_DIRS:
        raise FileNotFoundError('Unknown source mode')
    summary=read_json(REPO/'runs/local-suppression-verification-20261206-v1'/(mode+'-summary.json'))
    if summary.get('frame') != 67 or not summary.get('finite_outputs') or not summary.get('finite_proposals'): raise FileNotFoundError('Unverified recording')
    records=REPO/'runs/local-suppression-verification-20261206-v1'
    inputs=read_json(records/(mode+'-inputs.json')); audit=read_json(records/(mode+'-audit.json')); coverage=read_json(records/(mode+'-checkpoint-coverage.json'))
    checkpoint=read_json(REPO/'runs/local-bulk-acquisition-20261206-v1/scoring-contract-v1.json')['checkpoint_sha256']
    if inputs['original_frame']!=67 or inputs['sequence']!='Clear/2025_04_15_08_25_27' or audit['state']!=mode or audit['state_before']!=audit['state_after'] or coverage['sha256']!=checkpoint or coverage['blocking'] or audit['interventions']!={'suppress_event':mode!='S5','suppress_radar':mode=='SER'}: raise ValueError('Incompatible source recording')
    result=numeric_npz(SOURCE_SMOKE/SOURCE_MODE_DIRS[mode]/'private-outputs.npz',summary['artifact_sha256'])
    result['provenance']={'dataset':'DSERT-RoLL','weather':'Clear','sequence':'2025_04_15_08_25_27','frame':'67','model':mode,'prediction_sha256':summary['artifact_sha256'],'checkpoint_sha256':read_json(REPO/'runs/local-bulk-acquisition-20261206-v1/scoring-contract-v1.json')['checkpoint_sha256'],'record':'verified source smoke','configuration_sha256':inputs['config_sha256'],'policy':audit['interventions']}
    return result

def target_recording(drive, frame, metadata):
    summary = read_json(REPO/'runs/local-cmht-target-smoke-20261206-v1/summary.json')[drive]
    result = numeric_npz(SMOKE/drive/'private-outputs.npz', summary['artifact_sha256'])
    result['provenance'] = {
        'model': 'Frozen target baseline', 'mode': 'Recorded smoke output', 'frame': frame, 'drive': drive,
        'checkpoint_sha256': read_json(REPO/'runs/local-bulk-acquisition-20261206-v1/scoring-contract-v1.json')['checkpoint_sha256'],
        'prediction_sha256': summary['artifact_sha256'], 'policy': metadata['smoke']['flags'],
    }
    return result

def recorded_models(identity, assets, requested=None):
    dataset, sequence, frame = identity
    if not assets:
        return {}
    if identity == ('source','Clear/2025_04_15_08_25_27','67'):
        expected = SOURCE_SCENE.hashes
        names = {'lidar':'LIDAR_LIVOX_Tilted/0067.npy','radar':'RADAR_Tilted/0067.npy',
                 'rgb':'rectified_crop_RGB_L/0067.jpg','thermal':'rectified_THERMAL_L/0067.png',
                 'label':'label.pkl'}
        modes = [requested] if requested else SOURCE_MODE_DIRS
        results = {}
        for mode in modes:
            needed = set(names) - ({'radar'} if mode == 'SER' else set())
            if not all(assets.get(k) and assets[k][1]['sha256']==expected[sequence+'/'+names[k]] for k in needed):
                continue
            try:
                if mode == 'S5':
                    expected_grid = read_json(REPO/'runs/local-source-smoke-input-20261206-v1/event-grid.json')['grid_sha256']
                    if voxel_digest(read_sensor(BULK_ROOT,assets['event'])[0]) != expected_grid:
                        continue
                results[mode] = source_recording(mode)
            except (OSError, ValueError, KeyError):
                continue
        return results
    if dataset == 'target' and requested in (None,'frozen-target') and frame in frames(sequence):
        meta = metadata(sequence,frame)
        if 'frozen-target' in meta['models']:
            hashes = meta['smoke']['hashes']
            required = ['lidar','rgb','thermal'] + ([] if meta['smoke']['flags']['suppress_radar'] else ['radar'])
            if all(assets.get(sensor) and assets[sensor][1]['sha256']==hashes.get(RECEIPT_KEYS[sensor]) for sensor in required):
                try:
                    return {'frozen-target': target_recording(sequence,frame,meta)}
                except (OSError, ValueError, KeyError):
                    return {}
    return {}

class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        try:
            if self.headers.get('Host','') not in (f'127.0.0.1:{self.server.server_port}', f'localhost:{self.server.server_port}'): return self.send_error(403)
            url=urlsplit(self.path); q=parse_qs(url.query); path=url.path
            if path == '/api/overview':
                contract=read_json(REPO/'runs/local-bulk-acquisition-20261206-v1/scoring-contract-v1.json')
                manifest=read_json(REPO/'runs/local-cmht-geometry-20261206-v1/manifest-summary.json')
                return self.json({'contract':contract,'manifest':manifest,'sample_root_available':ROOT.is_dir(),'drives':{d:frames(d) for d in DRIVES}})
            if path == '/api/run-summaries':
                fields = ('frame', 'count', 'classes', 'proposal_count', 'dtype', 'gpu',
                          'elapsed_seconds', 'peak_allocated_bytes', 'peak_reserved_bytes',
                          'finite_outputs', 'finite_proposals', 'software', 'artifact_sha256')
                def summary_fields(record):
                    return {key: record[key] for key in fields}
                records = REPO/'runs/local-suppression-verification-20261206-v1'
                source = {mode: summary_fields(read_json(records/(mode+'-summary.json')))
                          for mode in SOURCE_MODE_DIRS}
                target_records = read_json(REPO/'runs/local-cmht-target-smoke-20261206-v1/summary.json')
                target = {drive: summary_fields(record) for drive, record in target_records.items()}
                return self.json({'source': source, 'target': target})
            if path in ('/api/smoke-resources','/api/smoke-resources.csv'):
                rows = []
                for mode in SOURCE_MODE_DIRS:
                    try:
                        record = source_recording(mode)
                    except (OSError, ValueError, KeyError):
                        continue
                    report = read_json(REPO/'runs/local-suppression-verification-20261206-v1'/(mode+'-summary.json'))
                    rows.append({'model':mode,'frame':67,'elapsed_seconds':report['elapsed_seconds'],
                                 'peak_allocated_bytes':report['peak_allocated_bytes'],
                                 'peak_reserved_bytes':report['peak_reserved_bytes'],
                                 'prediction_sha256':record['provenance']['prediction_sha256']})
                if path.endswith('.csv'):
                    if not rows: return self.send_error(404)
                    stream = io.StringIO()
                    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                    writer.writeheader()
                    writer.writerows(rows)
                    return self.send_bytes(stream.getvalue().encode(),'text/csv; charset=utf-8')
                return self.json(rows)
            if path == '/api/sealed-catalog':
                entries = sealed_frames(BULK_ROOT)
                return self.json([{'dataset':d,'sequence':s,'frame':f,'sensors':list(assets)} for (d,s,f),assets in entries.items()])
            if path in ('/api/sealed-scene', '/api/sealed-sensor', '/api/recorded-models', '/api/recorded-output'):
                identity = tuple(q.get(k,[''])[0] for k in ('dataset','sequence','frame'))
                sensor = q.get('sensor',[''])[0]
                assets = sealed_frames(BULK_ROOT).get(identity,{})
                if path in ('/api/recorded-models','/api/recorded-output'):
                    requested = q.get('model',[''])[0]
                    recordings = recorded_models(identity, assets, requested if path.endswith('output') else None)
                    if path == '/api/recorded-models':
                        return self.json({mode: data['provenance'] for mode,data in recordings.items()})
                    record = recordings.get(requested)
                    return self.json(record) if record is not None else self.send_error(404)
                if path == '/api/sealed-scene':
                    if 'label' not in assets: return self.send_error(404)
                    annotations, cameras, _ = scene(BULK_ROOT, identity, assets)
                    return self.json({'annotations':annotations,'calibration':cameras})
                asset = assets.get(sensor)
                if not asset or sensor not in ('lidar','rgb','thermal','radar','event'): return self.send_error(404)
                data, extension = read_sensor(BULK_ROOT, asset)
                if sensor == 'lidar': return self.send_bytes(lidar_display(data),'application/octet-stream')
                if sensor == 'event': return self.send_bytes(event_slice(data,int(q.get('bin',['0'])[0])),'application/octet-stream')
                if sensor == 'radar':
                    _, _, calibration = scene(BULK_ROOT, identity, assets)
                    return self.send_bytes(radar_display(data, calibration),'application/octet-stream')
                if extension not in ('png','jpg'): return self.send_error(404)
                return self.send_bytes(data,'image/png' if extension == 'png' else 'image/jpeg')
            if path == '/api/source-scene': return self.json(SOURCE_SCENE.metadata())
            if path == '/api/source-points': return self.send_bytes(SOURCE_SCENE.points(q.get('sensor',[''])[0]),'application/octet-stream')
            if path == '/api/source-image':
                sensor=q.get('sensor',[''])[0]
                if sensor not in ('rgb','thermal'): return self.send_error(404)
                return self.send_bytes(SOURCE_SCENE.read(sensor),'image/jpeg' if sensor=='rgb' else 'image/png')
            if path == '/api/source-comparison':
                mode=q.get('model',[''])[0]
                if mode not in SOURCE_MODE_DIRS: return self.send_error(404)
                result = source_recording(mode)
                return self.json(result)
            if path == '/api/frame': return self.json(metadata(q.get('drive',[''])[0],q.get('frame',[''])[0]))
            if path == '/api/predictions':
                d=q.get('drive',[''])[0]; fr=q.get('frame',[''])[0]; model=q.get('model',[''])[0]
                m=metadata(d,fr)
                if model != 'frozen-target' or not m['smoke'] or any(s['base']['verification']=='failed' for s in m['sensor_services']['services']): return self.send_error(404)
                return self.json(target_recording(d,fr,m))
            if path in ('/api/asset','/api/points'):
                d=q.get('drive',[''])[0]; fr=q.get('frame',[''])[0]; sensor=q.get('sensor',[''])[0]
                p=file_for(d,fr,sensor)
                if not p: return self.send_error(404)
                if path == '/api/points' and sensor in ('lidar','radar'): return self.send_bytes(points(p,sensor),'application/octet-stream')
                if path == '/api/asset' and sensor in ('rgb','thermal'): return self.send_bytes(p.read_bytes(),'image/png' if p.suffix=='.png' else 'image/jpeg')
                return self.send_error(404)
            static={'/':'index.html','/app.js':'app.js','/style.css':'style.css','/comparison.js':'comparison.js','/d3.min.js':'d3.min.js','/science.js':'science.js'}
            if path in static:
                p=HERE/'static'/static[path]; return self.send_bytes(p.read_bytes(),{'html':'text/html; charset=utf-8','js':'text/javascript; charset=utf-8','css':'text/css; charset=utf-8'}[p.suffix[1:]])
            self.send_error(404)
        except (ValueError, OSError, KeyError, json.JSONDecodeError): self.send_error(400, 'Unavailable or invalid artifact')
    def json(self,obj): self.send_bytes(json.dumps(obj,allow_nan=False).encode(),'application/json')
    def send_bytes(self,data,typ):
        self.send_response(200); self.send_header('Content-Type',typ); self.send_header('Content-Length',str(len(data))); self.send_header('Cache-Control','no-store'); self.send_header('X-Content-Type-Options','nosniff'); self.end_headers(); self.wfile.write(data)
    def log_message(self,fmt,*args): pass

if __name__ == '__main__':
    import argparse
    import webbrowser

    parser = argparse.ArgumentParser(description='Serve DSERT Adapt on Windows or Linux.')
    parser.add_argument('--open', action='store_true', help='Open the app in the default browser.')
    parser.add_argument('--port', type=int, default=8000, help='Local port for the app.')
    args = parser.parse_args()
    url = f'http://127.0.0.1:{args.port}/'
    with ThreadingHTTPServer(('127.0.0.1', args.port), Handler) as app:
        print(f'DSERT Adapt: {url}', flush=True)
        if args.open:
            from threading import Thread
            Thread(target=webbrowser.open, args=(url,), daemon=True).start()
        app.serve_forever()

