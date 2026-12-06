# Sensor-service architecture and reference traceability

This is a research application interface inspired by **AUTOSAR Explanation of Automated Driving Interfaces**, Adaptive Platform Release 19-03, document 913. It is not an AUTOSAR runtime, certified implementation, ISO 23150 implementation, ECU simulator or safety system. The reference explicitly excludes raw-data interfaces from its standardization scope. RGB, thermal, LiDAR, radar and event dataset access here is a project-specific extension, not a standardized AUTOSAR raw-data interface.

| Reference | Application interpretation | Current implementation / limit |
|---|---|---|
| 3.1–3.2 supplier interface and API | Common vocabulary for independently implemented adapters | Version 1.0 `sensor_service.py`; CMHT sample only, source adapter not implemented |
| 3.3–3.4 fusion and integration | Describe available inputs and coordinate context before use | Sensor monitor shows capabilities and native LiDAR coordinate frame; no fusion runtime or calibration transforms added |
| 3.5 testing | Verify contract and artifact identity | Unit tests cover representative policy and receipt hashes; broader integration tests remain |
| 3.6 simulation reuse | Reuse frame interface for recorded replay | Playback reads recorded frames, not simulation; no prefetch or recorded timing |
| 4 and figures 4.1–4.3 | Separate sensor-facing adapter from consumers | Local dataset adapter → service metadata → visualization; no communication stack or ECU |
| 5.1–5.2 and figure 5.2 | Distinguish sensor services from object-level output | Sensor metadata is separate from recorded detector NPZ; tracking, landmark and roadmark services are not implemented |
| 5.3 and figures 5.3–5.5 | Stable mandatory metadata plus optional capability signature | Base, capabilities and optional fields are explicit; this is local application negotiation, not service registration or AUTOSAR events |
| 5.4–5.5 | Versioned and checked configuration | Contract version 1.0; recorded target frame, receipt flags, state and hashes checked. Full configurable model/fold registry remains unimplemented |

The base contract contains dataset, sequence, frame, sensor, status, physical release support, local file status, model policy and verification state. Capability booleans describe adapter support, while optional values can be null when unavailable. A capability is not a promise that a specific frame has a local file. Visualization visibility is controlled separately in the browser and never changes input policy. A hash is called verified only when a matching receipt supplies a digest and the local file matches it; no digest is invented for other frames.

The server reads the existing converted CMHT sample tree and four target smoke NPZs. It checks original frame, drive, event/radar suppression flags, detector-executed and unchanged-state receipt fields, sensor hashes when provided, and prediction artifact hash against the committed smoke summary. It does not import or execute the detector. The conceptual pipeline is not an execution trace. The scoring contract remains read-only and its evaluator remains authoritative.

## Known gaps

The unified source dataset adapter, sealed bulk manifests, timestamp and calibration metadata, explicit connection-time configuration negotiation, comparison workspace, projection overlays, configurable model registry, production metrics and CSV export are not implemented. The replay speed is a display interval, not recorded sensor timing, and no prefetch occurs. The viewport is a simple canvas projection and lacks frustums, panning and object picking. Full-screen is browser full-screen, not a complete presentation mode. No claim of production readiness is made.
