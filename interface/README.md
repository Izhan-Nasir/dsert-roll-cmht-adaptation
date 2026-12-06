# DSERT Adapt — initial research interface

This is an **incomplete, read-only prototype**, isolated on the `interface-development` branch. It does not modify the detector, scientific contract, active research checkout, datasets, or checkpoints. It uses Python 3.10+ standard library and browser-native JavaScript; no packages or detector environment changes are required.

## Run in WSL

From this directory: `bash start.sh`, then open http://127.0.0.1:8000. Stop with Ctrl+C. The server binds to loopback only. The default data locations are relative to the WSL home directory; override `DSERT_CMHT_ROOT` with the verified converted geometry sample root and `DSERT_SMOKE_ROOT` with the verified target-smoke directory. They are read-only and remain outside Git. Example: `DSERT_CMHT_ROOT=/path/to/converted bash start.sh`.

Run checks with `python3 -m unittest -v test_server.py`. `node --check static/app.js` checks JavaScript syntax when Node is available.

## What works

Ten navigation sections; contract-backed overview and modality policy; verified target drive counts; research and adaptation explanations; explicit pending states. Dataset Explorer and Perception Studio browse the 12 verified CMHT geometry samples, load RGB and thermal images lazily, stream decimated LiDAR as float32 binary, render converter-produced yaw-box corners, and expose original frame IDs, basic availability, and smoke receipt status. Drag the cloud to rotate, scroll to zoom, and use the view controls. The service does not launch inference or compute scientific metrics. The visualizer is an elementary CPU canvas projection, not a full 3D engine.

## Not implemented

Source dataset browsing, full target manifests and exclusion browsing; radar/event display, sensor projections and calibration views; prediction/proposal decoding, model selection and provenance registry; selectable boxes and detection confidence tables; production result and CSV adapters; interactive distributions and complete charts; paired qualitative case selection; presentation comparison, synchronized cameras and fullscreen mode; live inference; detailed machine inventory; screenshots; comprehensive interaction and performance tests. Existing NPZ smoke predictions are deliberately not interpreted until their schema and geometry are verified. A3/A4 and production evaluation must not be presented as complete.

## Architecture and API

`server.py` reads the sealed JSON contract and manifest summary in this checkout and a configured private sample tree. `/api/overview` provides those records and available local frame IDs; `/api/frame?drive=…&frame=…` returns converter-audit boxes and an optional verified smoke receipt; `/api/asset?...&sensor=rgb|thermal` serves only matching image files; `/api/points?...&sensor=lidar` returns display-only little-endian x/y/z/intensity float32 records, capped at 20,000 points. Drive, sensor and numeric frame identifiers are allowlisted, resolved paths are checked against the configured root, and arbitrary paths and shell commands are not accepted. The API assumes trusted local users and is not intended for a public network.

The point and box conventions are taken from the existing converter output: native CMHT LiDAR +x forward, +y left, +z up, metres, and yaw-box corners from `corner-audit.json`. Display decimation never modifies source files or scientific inputs. The private sample directory should be an immutable completed artifact; do not point the service at a directory currently being written.

## Future artifact integration

First verify each production artifact's schema, provenance, completion marker and identity against the sealed contract. Add a read-only adapter and fixture tests for that exact schema. Read only atomically completed outputs; never scan a live partial shard. Make model availability conditional on matching checkpoint, fold, and frame. Present evaluator-produced metrics without recomputing scientific quantities in the browser. Adapted checkpoints and the approved qualitative selection remain pending until their actual records exist. Any future live launcher needs a separate approval and robust cross-process GPU exclusion; this prototype intentionally provides no launcher.

## Continuation status (workstation revision)

Perception Studio is now the landing page. Its compact workstation includes synchronized RGB/thermal and BEV panels, a collapsible detection inspector, timeline, layer toggles, radar display, color and point-size controls. Four target smoke outputs are decoded from the actual numeric NPZ schema only after their SHA-256 matches the committed smoke summary; the corresponding verified frame receipt must also match. The output contains original model scores, labels, yaw boxes and ROIs. Box corners use the detector's center, dimensions and yaw convention; ground-truth corners come directly from the converter audit. These are smoke outputs, not evaluation results. The displayed raw radar points are not filtered model input.

Still incomplete: five sealed bulk shards were found, but their manifest-backed frame index is not implemented; only the original 12 geometry samples are browsable. The verified source S5/SE/SER outputs are not yet connected. No side-by-side comparison, full model registry, evaluator artifact adapter, CSV export, camera box projection, full-screen demonstration, or comprehensive screenshot/test suite is implemented. The results pages remain pending placeholders. The viewer does not currently pan and does not show individual confidence text in the viewport. No production-ready completion claim is made.

Browser smoke check at the available default viewport: loaded target frame 90 with 23 recorded detections, enabled proposals, switched to BEV, and navigated to frame 3064, where the missing-output state appeared. The requested 1920×1080 and 1440×900 test matrix, every-control test, malformed HTTP artifacts, and screenshots of each section have not been completed. Five Python adapter tests pass, including hashes and expected four-frame output counts; this does not replace the requested browser suite.

The Windows-mounted worktree reports executable-bit differences for existing tracked research files because of filesystem mode semantics. `git -c core.filemode=false status` shows the real content changes without changing repository configuration or mass-editing files. Commits are restricted to `interface/`.

## Sensor-service workstation update

The versioned project-specific sensor metadata contract and Sensor Service Monitor are implemented for the existing CMHT sample adapter. The monitor separates release support, local availability, policy, capability and hash verification. A conceptual clickable pipeline and display playback speed/full-screen controls were added. See [ARCHITECTURE.md](ARCHITECTURE.md) for reference traceability and the substantial remaining gaps. Source dataset support, recorded comparison, full artifact registry and complete presentation mode remain unimplemented.

The Model Comparison page now reads the three hash-verified S5, SE and SER source smoke outputs for original frame 67 and displays their recorded final boxes and proposal counts side by side. It is a table comparison, not the requested synchronized 3D comparison. Source dataset browsing, sealed bulk browsing, complete registry, scientific results adapters and the other gaps above remain open.
