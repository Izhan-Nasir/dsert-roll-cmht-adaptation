"""Versioned application sensor contract; not an AUTOSAR or ISO implementation."""
import hashlib

VERSION='1.0'
SENSORS=('rgb','thermal','lidar','radar','event')
RECEIPT_KEYS={'rgb':'rgb_left_path','thermal':'thermal_left_path','lidar':'livox_path','radar':'radar_path'}

def sensor_services(drive, frame, files, smoke):
    if not drive or not str(frame).isdigit(): raise ValueError('invalid frame identity')
    result=[]
    for sensor in SENSORS:
        path=files.get(sensor); physical='unsupported' if sensor=='event' else 'present_in_release'
        policy='suppressed' if sensor=='event' or (sensor=='radar' and drive!='dusk_clear_0') else 'enabled'
        local='available' if path else ('unsupported' if sensor=='event' else 'unavailable')
        expected=(smoke or {}).get('hashes',{}).get(RECEIPT_KEYS.get(sensor,''))
        verification='not_recorded'
        if path and expected:
            actual=hashlib.sha256(path.read_bytes()).hexdigest()
            verification='verified' if actual==expected else 'failed'
        if verification=='failed': status='invalid'
        elif local=='unsupported': status='not_supported'
        elif local=='unavailable': status='expected_unavailable'
        elif policy=='suppressed': status='available_suppressed'
        else: status='available_enabled'
        # Capability is stable for the adapter; availability is frame-specific.
        capability={'image':sensor in ('rgb','thermal'),'point_cloud':sensor in ('lidar','radar'),
                    'recorded_event_voxel':False,'calibration_metadata':False,'recorded_timestamp':False}
        result.append({'base':{'contract_version':VERSION,'dataset':'CMHT','sequence':drive,'frame':str(frame),
                              'sensor':sensor,'status':status,'physical_support':physical,'local_file':local,
                              'model_input_policy':policy,'verification':verification},
                       'capabilities':capability,
                       'optional':{'coordinate_frame':'native CMHT LiDAR' if sensor in ('lidar','radar') else None,
                                   'units':'metres' if sensor in ('lidar','radar') else None,
                                   'timestamp':None,'calibration_reference':None,
                                   'format':path.suffix.lower()[1:] if path else None,
                                   'artifact_sha256':expected if verification=='verified' else None,
                                   'quality':'No sensor health telemetry recorded'}})
    return {'version':VERSION,'services':result}
