# Project progress

Izhan confirmed that GPU Build v7 is still queued. CPU Detector Build v1 was submitted to compile CUDA 11.1 extensions for T4 compute capability 7.5 with no GPU assigned. Its temporary setup change bypasses the device-visibility check for compiling deformable attention. The pinned source file is restored even if compilation fails. The CPU job must pass the link probe and save a private environment archive. A later T4 session must restore it and execute the detector. [CPU build notebook](https://www.kaggle.com/code/izhannasir/dsert-cmht-cpu-detector-build)

CPU metric fixture v2 passed all five cases with the pinned Waymo evaluator. The adapter returned AP 1.0 for a perfect match and the inclusive 70 m boundary, 0.0 for disjoint boxes and empty predictions, and null for empty ground truth. The environment used protobuf 3.19.6. The synthetic results establish the behavior of these cases. Study AP remains pending. [Fixture receipt](runs/vehicle-metric-fixtures/summary.json) · [Private fixture run](https://www.kaggle.com/code/izhannasir/dsert-cmht-vehicle-metric-fixtures?scriptVersionId=378710549)

The metadata-only CMHT raw staging plan reproduced all 8,996 eligible IDs and the 17 exclusions. Six planned shards omit night radar payloads and retain dusk radar. The largest estimated raw staging peak is 7,999,802,573 bytes, including the per-shard reserve. Raw and converted files require separate accounting before bulk acquisition. [Plan receipt](runs/cmht-target-raw-plan/summary.json)

The CPU metric fixture loaded the pinned native Waymo evaluator. Its first run reached AP calculation and failed at the adapter's strict [0,1] range check. The second version logs the observed value for material deviations and permits only floating-point excursions within 1e-5 at either endpoint. The fixture covers a perfect hit, a miss, empty inputs and the 70 m boundary. [Private fixture](https://www.kaggle.com/code/izhannasir/dsert-cmht-vehicle-metric-fixtures)

Detector Build v6 passed the project dependency install, the compiled CUDA kernel and the CUDA scatter operation. It reached compilation of iou3d_nms, then failed during the shared-library link at 708.9 seconds. Python's packaged linker command supplied -Wl,--sysroot=/, and the linker could not resolve /lib64/libm.so.6 and /lib64/libmvec.so.1. Private Detector Build v7 was submitted with the conda compiler selecting its own sysroot and a short shared-library link probe before full compilation. The evaluator is still pending a native-op fixture. [Build v6 receipt](runs/detector-build-v6/summary.json) · [Private build v6](https://www.kaggle.com/code/izhannasir/dsert-cmht-detector-build?scriptVersionId=378705431)

The draft Vehicle evaluator adapter applies the proposed common region to both predictions and GT, supplies raw difficulty zero and counts retained observations. It handles no-GT and no-prediction cases explicitly because the pinned wrapper calls max on the prediction scores. Validate against the pinned Waymo ops before using it for the study. [Adapter](scripts/waymo_vehicle_eval.py)

The source frame index check completed on Kaggle CPU. The hash-verified sequence annotation contains exactly one frame with the staged Livox path. Both its released sample index and its position in the sequence are 67. The checked-in source-forward notebook locates the mounted environment, private checkpoint and validated event grid, and uses the pinned detector's source-forward script. It is ready for execution once the GPU build archive exists. [Frame-index receipt](runs/source-smoke-input/frame-index.json)

## Native dependency repair accepted by CPU checks

Native Wheels v2 imported the conda-forge pycocotools 2.0.2 build. Verbose SharedArray output identified the missing crypt.h header included by Python.h. Native Wheels v3 installed libxcrypt, built SharedArray 3.2.4 and checked both imports after restoring the saved Python/GCC archive. Detector Build v6 was then submitted as an internet-enabled private T4 job. It reuses the repaired prefix when mounted, can provision the same dependencies without an attachment, and requires a real CUDA scatter operation to pass before compiling the detector. The full build and first-frame forward remain pending. [CPU receipt](runs/native-wheels-v3/summary.json) · [Private build](https://www.kaggle.com/code/izhannasir/dsert-cmht-detector-build)

Native Wheels v2 was submitted to private Kaggle CPU. It solves for a prebuilt pycocotools in the Python 3.6 conda environment, builds SharedArray 3.2.4 separately with verbose logs, and checks both imports before publishing a reusable archive. The GPU retry depends on that result. The PyG CUDA 11.1 index's CPython 3.6 torch_scatter link points to its CUDA 11.3 directory, which matches the artifact pip selected in Build v5. Do not report it as a verified CUDA 11.1 binary. Verify the scatter operation on the GPU before accepting the environment. [PyG index](https://data.pyg.org/whl/torch-1.10.0%2Bcu111.html)

## CUDA and PyTorch pass on T4, dependency build blocked

Detector Build v5 provisioned Python and GCC, installed CUDA 11.1.1, compiled and executed the write-42 kernel and ran Torch 1.10 on a T4. It installed the sparse and metric packages. At 511 seconds, pip returned exit 1 while installing project requirements. Wheel builds for pycocotools 2.0.7 and SharedArray 3.2.4 failed. The fallback branch rebuilt the Python/GCC prefix. The native extensions and source inference were not reached. [Stage record](runs/detector-build-v5/summary.json)

The short private CPU diagnostic used the same Python/GCC environment, NumPy 1.19.5, Cython 0.29.33 and disabled pip build isolation. Building the pycocotools wheel still returned exit 1. SharedArray was later in the loop and was not tested separately. The surfaced log gives a packaging failure without a specific compiler diagnostic. Next repair option is to use a compatible prebuilt pycocotools package and test SharedArray independently on CPU with verbose compiler logging. The pinned detector requirements leave both versions open. Require runtime imports before another GPU attempt. [CPU reproduction](https://www.kaggle.com/code/izhannasir/dsert-cmht-native-wheels)

## Build attachment and frozen-forward entry point

Kaggle owner UI save v4 successfully attached the CPU toolchain. Its recorded settings had internet off. Detector Build v5 was submitted from the same launcher with internet enabled. Kaggle confirmed private T4 execution and reported RUNNING. Its metadata omitted the input list, so reuse of the archive requires confirmation from the stage log. The script can provision the same compiler if the archive is absent. [Build notebook](https://www.kaggle.com/code/izhannasir/dsert-cmht-detector-build)

The [source-forward script](scripts/kaggle_source_forward.py) selects original frame 67 by its Livox path, verifies the checkpoint digest, checks names and shapes per model module, and runs a batch-one FP32 forward using the pinned detector's dataset, collation and GPU transfer functions. It records finite prediction counts and peak allocated GPU bytes. Python 3.6 syntax was checked locally. GPU execution remains pending.

## Checkpoint acquired and verified on Kaggle

The CPU producer streamed checkpoint_epoch_20.pth directly from the pinned original release into a private Kaggle notebook output. Its 1,418,450,503 bytes matched the full published SHA-256. The workstation received only the small receipt. Detector weight coverage and inference remain pending. Izhan approved yaw-only Vehicle scoring. Detector Build v3 was saved privately with QuickSave and the verified CPU-prefix restore code. The MCP metadata confirmed privacy and GPU settings but did not confirm the input mount. Owner UI attachment and Save & Run All were requested. [Verified checkpoint receipt](runs/checkpoint-verification/summary.json) · [Execution plan](IMPLEMENTATION_PLAN.md)

## Vehicle label census completed

Private CPU census v1 read original label members across all 8,996 eligible frames. Among 18,162 Vehicle box observations, 965 had absolute roll or pitch above 1e-6 radians. In the proposed forward sector, 252 of 6,648 were tilted. Dropping roll and pitch displaced at least one corner by over 0.10 m on 55 sector boxes, with a maximum of 0.270 m. These are repeated frame observations. No inference or AP comparison was involved. Detector Build v2 now has Kaggle status CANCEL_ACKNOWLEDGED and no returned log or output. [Per-drive results](runs/cmht-vehicle-tilt/summary.json) · [Private census](https://www.kaggle.com/code/izhannasir/dsert-cmht-vehicle-tilt-census?scriptVersionId=378633781)

## Target geometry and GPU allocation

Izhan confirmed in the owner UI that Detector Build v2 is queued. CPU Geometry Check v1 completed on the original first, middle and last labeled frames from all four drives. Across 26 boxes, two in night_rain_1 had nonzero roll or pitch above 1e-6 radians. Representing those cuboids with center, dimensions and yaw alone displaced a corner by up to 0.274 m. The other three drives' sampled corners agreed within 1e-15 m. On corners deeper than one metre, two pinhole projection implementations using the same calibration agreed within 1.6e-11 pixels. This measures implementation consistency. Physical reprojection accuracy requires independent image observations. Before locking converted GT, quantify tilt and corner displacement across eligible Vehicle labels. [Per-drive receipt](runs/cmht-geometry-check/summary.json) · [Private geometry run](https://www.kaggle.com/code/izhannasir/dsert-cmht-geometry-check?scriptVersionId=378631939)

## CPU preparation completed independently of GPU allocation

Source smoke input v2 converted validation frame 67 with the pinned upstream event preprocessor. Its private output contains a finite float32 grid with shape (5, 704, 1152) and 345,705 nonzero values. CPU Toolchain v1 built Python 3.6.15 and GCC 9.5.0. It restored the 287,184,377-byte archive at /tmp/dsert-build/env, ran Python and compiled and executed a C++ program. Both CPU jobs completed. The checked-in detector launcher can reuse the verified archive when mounted. The previously submitted detector build v2 keeps its original code. CUDA compilation, a fresh GPU-session mount, checkpoint loading and inference remain pending. [Grid receipt](runs/source-smoke-input/grid.json) · [Toolchain receipt](runs/cpu-toolchain/summary.json)

## First source frame staged on Kaggle

Private CPU producer v1 staged original frame 67 from the approved validation window in Clear/2025_04_15_08_25_27. It checked the pinned validation split and window, verified six member sizes and recorded SHA-256 for all five raw sensor files and the sequence label file. The members total 7,572,607 bytes. Only the receipt and notebook code were brought into Git. A consumer must select original frame 67 from the full sequence labels and generate its event grid before inference. Detector build v2 had no stage log at this check. [Input receipt](runs/source-smoke-input/summary.json) · [Private source output](https://www.kaggle.com/code/izhannasir/dsert-cmht-source-smoke-input?scriptVersionId=378628151)

Izhan approved the toolchain repair. Kaggle accepted private Detector Build v2 with internet, the T4 shape and a one-hour execution limit. The first status call returned an empty object. The notebook provisions Python 3.6, GCC 9 and CUDA 11.1.1 in temporary storage, then requires a GPU kernel to write and return the value 42 before installing the detector. Later stages compile the detector, load the Waymo ops and archive the environment privately. Completion and fresh-session restoration are pending. [Private build notebook](https://www.kaggle.com/code/izhannasir/dsert-cmht-detector-build)

The combined private detector build v1 ran on two Tesla T4s. Its compatibility check stopped before installation because all three CUDA paths resolved to nvcc 13.0.88 and the released stack calls for CUDA 11.1. GCC/G++ 13.3 was on PATH. The versioned GCC/G++ 10 and 11 probes found no executables. Working storage reported 20.94 GB free and temporary storage was on a separate device. The detector has yet to compile or run. The recommended repair is a session-local CUDA 11.1 toolkit and compatible host compiler, followed by a tiny compiled GPU test in the same build job. [Build record](runs/detector-build-v1/summary.json) · [Private run](https://www.kaggle.com/code/izhannasir/dsert-cmht-detector-build?scriptVersionId=378625086)

## GPU inventory follow-up

Izhan checked the owner UI and saw GPU Build Inventory version 2 queued for two T4s at a displayed age of 14 minutes. A subsequent MCP check still returned an empty status object and no inventory log. Keep the existing job and poll for its report. The five-minute execution timeout does not establish an allocation deadline. Once the report arrives, use the actual toolkit, compiler and filesystem measurements for the build decision. The following paragraph records the earlier MCP-only observation.

Kaggle confirms private version 2 of the corrected T4 inventory, but its status and output-file listing returned empty objects and its session log was empty. The quota check reported 39.391 GPU seconds used and zero reserved. These observations leave the execution state unresolved. Check the version status in the owner UI before scheduling another GPU job. If complete, recover the small gpu-environment.json and verify its device, nvcc, host compiler and filesystem entries. [Private inventory notebook](https://www.kaggle.com/code/izhannasir/dsert-cmht-gpu-build-inventory)

## Legacy build inventory

Bounded wheel range probes measured 6,314,520,735 expanded bytes for the seven selected binary wheels. Waymo 1.3.1 explicitly requires tensorflow-gpu 2.0.0. The matching CPython 3.6 build expands to 1,208,081,517 bytes. Spconv 2.1.25 requires cumm-cu111 >=0.2.9,<0.3.0 and a matching wheel was measured. Budget 8,452,167,013 bytes for the seven expanded wheels with the Torch archive retained, before interpreter, transitive dependencies, CUDA toolkit, build scratch and environment packaging. The corresponding build-volume peak is still unknown. No wheels were installed. The T4 v2 inventory had empty stdout and MCP returned an empty status at the time of recording. T4 v1 had failed before running because the notebook lacked a kernel name, which v2 corrects. [Inventory evidence](runs/legacy-build-inventory/summary.json)

## Kaggle legacy environment preflight

The short private CPU run reported Python 3.13.18, GCC/G++ 13.3, glibc 2.39, CMake 3.31.10, Mamba 0.11.3 and 20,940,554,240 bytes free in the working directory. The CPU image exposed no nvcc or /usr/local/cuda paths. The GPU image's toolkit still needs inspection. Exact Linux CPython 3.6 wheels for PyTorch 1.10.0+cu111 and MMCV 1.4.0 returned HTTP 206 and ZIP signatures. PyPI metadata listed Linux CPython 3.6 wheels for spconv-cu111 and waymo-open-dataset-tf-2-0-0. The PyTorch wheel alone is 2,137,646,278 bytes. Package availability leaves transitive dependencies, compiler support, CUDA extensions and Waymo ops to validate. No packages or model data were acquired and no inference ran. GPU quota was 108,000 seconds total with 26.612 used and zero reserved. Astra should choose the legacy build path and estimate its peak disk, time and required approval before starting the build. [Private Kaggle preflight](https://www.kaggle.com/code/izhannasir/dsert-cmht-legacy-environment-preflight?scriptVersionId=378613621) · [Recorded results](runs/legacy-environment-preflight-20261205/summary.json)

## Approved inputs and next milestone (2026-12-05)

Izhan approved dusk radar retention, event-and-radar suppression on the three night drives, the matched SER source control and 8,996 complete evaluation IDs. The 17 excluded IDs remain in the audit. No detector forward or training run has occurred. The next milestone is the legacy environment and real-frame smoke.

## Historical small CMHT audit checkpoint

The Kaggle CPU audit checked all four original archive directories and 12 sample frames. All 9,013 labels have same-ID radar; the three night drives lack synchronized radar timing, and 17 labels lack thermal images. The private notebook saved the per-drive manifests and overlays. The next decision is approval of radar treatment and frame eligibility before bulk acquisition or a detector run. [Audit report](reports/cmht-m1-audit.md)

## 2026-12-05 · Proposal awaiting approval

The Kaggle feasibility probes are complete and the private manifest was recovered in a separate session. The study design awaits approval. Data acquisition, detector builds and training have not begun. The current milestone preserves notebook sources, feasibility evidence and project notes on GitHub and in a private Kaggle backup. [Study proposal](DECISIONS.md) · [Attachment verification](runs/intake-feasibility-20261205/attachment-verification.json)

The GitHub project was initially empty. The collaborator authorized normal milestone pushes and private Kaggle progress snapshots on 2026-12-05. Track small, reviewed project files on the main branch. Each completed milestone gets a private Kaggle archive of the exact Git commit and a checksum manifest. [Project repository](https://github.com/Izhan-Nasir/dsert-roll-cmht-adaptation)

## Evidence register against the brief’s open questions

| §6 | Read-only finding | Remaining acceptance check |
|---|---|---|
| 1, 5 · Event input | The registered DSERT loader maps camera_0 to left RGB, camera_1 to left thermal and camera_2 to left event. Image loading checks the sensor path and membership in IMAGE_SCALE. The event path is rewritten to VOXEL_L. The detector runs the event backbone if present, and fusion indexes the configured camera list. Merely omitting the event path is insufficient. | With suppression enabled, trace zero event-file opens, backbone and event attention calls, plus an exactly zero event slice before and after gating. Check the training pipeline for modality dropout. |
| 2, 3 · Call sites and gate | LoGoHead calls camera fusion at the first configured voxel location (x_conv3). x_conv4 is pooled. A second call processes ROI density queries and is disabled by the released config. Both use the same fusion implementation. The camera MLP ends in sigmoid with normalization disabled. Its mean is over all voxel rows and channels in the call, so batching can mix frames when computing gates. | Trace active calls and proposals with the released checkpoint. Include a tiny coverage check of the alternate call path. Compare one frame per forward throughout evaluation. |
| 4 · Indexing | One label.pkl per sequence contains info entries plus shared meta. The loader appends frames in split order, takes a global stride if requested and skips missing sequence metadata. The base loader uses sample_idx and sequence_len to compute sweep offsets and returns sequence_name. The released sweeps are [0,0], and both strides are one. The training loader retries empty GT by sampling another example from its own dataset. | Explicit index manifest for contiguous pilot windows, stable original IDs, checked path coverage, zero skipped entries and one prediction record per evaluation frame including empty frames. Training fallback may draw only from the three training drives. |
| 6 · Geometry | Loader reads Livox x/y/z/intensity and radar x/y/z/doppler from structured arrays. It composes radar-to-thermal with inverse LiDAR-to-thermal, and loads camera intrinsics and LiDAR-to-camera extrinsics. Empty radar gets a 50 m synthetic point, and the loader appends a 10 m sentinel. Eval reads the first seven values in gt_boxes_livox. | Verify axis directions, units, dimensions, box centre and yaw against actual labels, calibration and the authors’ projection example. Check image rectification, pose, ground height, timing, intensity and Doppler conventions in each drive. Exclude sentinels from point counts. |
| 7 · Weights and stages | Released config selects CenterPointMM with a second stage. Loading for inference accepts matching names and shapes and logs omissions. The model host advertises one 1,418,450,503-byte .pth file at revision `04115e7b5a81a006b713c916309034ee2000c959`. LFS advertises SHA-256 `0f248b0affdc0ff09333bd7c4cc751a2535299abb7491e8acd6340851d7dc034`. | Fetch from the original host only inside a controlled environment. Compute the actual hash before loading, enumerate top-level keys, epoch, optimizer-state presence and coverage separately for proposals, each backbone, fusion and refinement. A filename or partial load cannot certify the stages. |
| 8, 11 · Fit and platform | Kaggle's stock image assigned T4 ×2 and passed FP32 smoke on both devices. A requested A100 did not produce a device report before cancellation. | Verify the upstream Python 3.6, Torch 1.10, CUDA 11.1 build, actual throughput and training memory after approval. |
| 9, 12 · Evaluation | Wrapper keeps Level 1 and drops Level 2. Official Waymo TF metric ops use 3D Hungarian matching and Vehicle IoU 0.50. With distance_thresh=70 the wrapper keeps horizontal radius <70.5 m. The GT converter maps raw 0→1 and 1→2, treats missing difficulty as raw zero, and has its direct point-count filter commented out. The paper separately describes an X-axis restriction. | A shared front-region mask on both GT and predictions, an explicit common difficulty policy and fixtures for boundary, missing difficulty, differing density, perfect detection, empty predictions and empty GT. Confirm all upstream and upstream-of-evaluator filters on real examples. |
| 10 · Source data | Pinned Hugging Face dataset revision `a8e1162b1cc5c95e50ff2020d206af965758ddef` has six top-level weather directories and split/{train,val}.txt. The lists have 132 and 58 unique entries respectively, with zero overlap. Validation counts are Clear 30, Fog 9, Heavy_Rain 6, Light_Rain 5, Heavy_Snow 2, Light_Snow 6. One listed fog sequence exposed all sensor folders and label.pkl. These are manifest counts, independent of the paper’s split totals. | Establish byte totals for eligible members, inspect one real frame’s metadata and verify sequence paths before transfer. |
| 10 · Target data | Kaggle read the four extracted archive directories from McMaster and sampled a JSON member with ZIP CRC verification in each. The extracted night-rain-0 data are in drive_night_rain_0_bag.zip. Drive night_rain_2 contains 671 radar PCD files. Together the four correct archive containers are 21,041,010,523 bytes. | Validate timestamps, frame joins, usable radar returns, Doppler and extrinsics before treating any night drive as radar-present or missing in the experiment. |
| 13 · Tooling | Private CPU saves, internet, immutable version outputs and recovery via a UI-attached input were verified. Consumer v4 read 125,544 bytes and matched the producer digest. Earlier MCP-only attachment attempts left the consumer empty. | Verify the intended input version and manifest hash inside each future consumer. |

### Primary evidence

Detector inspection used upstream commit `158d3e1dce94ce804405ffbc2291351231431541`. [DSERT loader](https://github.com/Chohoonhee/DSERT-RoLL-3DOD/blob/158d3e1dce94ce804405ffbc2291351231431541/detection/al3d_det/datasets/dsert/dsert_dataset.py) · [Base loader](https://github.com/Chohoonhee/DSERT-RoLL-3DOD/blob/158d3e1dce94ce804405ffbc2291351231431541/detection/al3d_det/datasets/dataset.py) · [Checkpoint loading and forward path](https://github.com/Chohoonhee/DSERT-RoLL-3DOD/blob/158d3e1dce94ce804405ffbc2291351231431541/detection/al3d_det/models/centerpoint_MM_waymo.py)

The ROI call sites, gate and optimizer targets were read from the released implementation. [LoGoHead](https://github.com/Chohoonhee/DSERT-RoLL-3DOD/blob/158d3e1dce94ce804405ffbc2291351231431541/detection/al3d_det/models/modules/roi_heads/LoGoHead.py) · [Camera fusion](https://github.com/Chohoonhee/DSERT-RoLL-3DOD/blob/158d3e1dce94ce804405ffbc2291351231431541/detection/al3d_det/models/fusion_modules/voxel_with_point_projectionv2.py) · [Attention projections](https://github.com/Chohoonhee/DSERT-RoLL-3DOD/blob/158d3e1dce94ce804405ffbc2291351231431541/detection/al3d_det/models/ops/modules/ms_deform_attn.py) · [Released model configuration](https://github.com/Chohoonhee/DSERT-RoLL-3DOD/blob/158d3e1dce94ce804405ffbc2291351231431541/detection/tools/cfgs/det_model_cfgs/dsert/ours.yaml)

Metric behavior was checked against source and the supplied CVPR paper (Fig. 4, §5, Tables 3–4). [Metric implementation](https://github.com/Chohoonhee/DSERT-RoLL-3DOD/blob/158d3e1dce94ce804405ffbc2291351231431541/detection/al3d_det/datasets/dsert/dsert_eval_detection.py) · [Paper and project page](https://jeongyh98.github.io/dsert-roll/)

Release evidence was read from these sources. [Validation manifest](https://huggingface.co/datasets/jeongyh98/DSERT-RoLL/blob/a8e1162b1cc5c95e50ff2020d206af965758ddef/split/val.txt) · [Model release](https://huggingface.co/HoonheeCho/DSERT-RoLL-3DOD/tree/04115e7b5a81a006b713c916309034ee2000c959) · [FRDR file listing](https://doi.org/10.20383/103.01024) · [CMHT data paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC12175244/)

## Historical workstation access check

Public search indexed the original FRDR filenames and sizes, but the terminal could not open the original landing pages. Direct checks (PowerShell, read-only) produced:

```text
Invoke-WebRequest -UseBasicParsing 'https://doi.org/10.20383/103.01024' -TimeoutSec 12
The remote name could not be resolved: 'www.frdr-dfdr.ca'

Invoke-WebRequest -UseBasicParsing 'https://macdrive.mcmaster.ca/d/2d54f23bc41f48bd9a2d/' -TimeoutSec 12
The remote name could not be resolved: 'macdrive.mcmaster.ca'
```

The later Kaggle checks below supersede these workstation network errors. Data intake runs solely on Kaggle.

## Kaggle-only feasibility · 2026-12-05

The source and checkpoint probes returned HTTP 206 and the expected file signatures from their pinned Hugging Face objects. A complete validation-tree dry run selected 352 frames in 22 sequences with 2,124,538,597 source bytes and a peak planning bound of 7,979,700,965 bytes. The private manifest SHA-256 is `b7098079146c92ee6b8001dd1e161fc3ae31975c73cfedaf3e2a250b2b84a674`. The Kaggle working volume reported 20,940,541,952 free bytes. [Private intake run v1](https://www.kaggle.com/code/izhannasir/dsert-cmht-intake-check-20261205?scriptVersionId=378531250) · [Pinned validation manifest](https://huggingface.co/datasets/jeongyh98/DSERT-RoLL/blob/a8e1162b1cc5c95e50ff2020d206af965758ddef/split/val.txt)

| CMHT extracted content on MacDrive | Archive bytes | All members unpacked, bytes | Radar PCD files |
|---|---:|---:|---:|
| drive_dusk_clear_0.zip | 7,283,020,768 | 12,290,389,938 | 4,929 |
| drive_night_rain_0_bag.zip | 8,789,376,433 | 13,994,921,168 | 4,717 |
| drive_night_rain_1.zip | 3,742,185,917 | 6,121,338,133 | 2,078 |
| drive_night_rain_2.zip | 1,226,427,405 | 2,012,636,156 | 671 |

MacDrive supplied HTTP 206, total sizes, seekable ZIP directories and readable JSON members. The FRDR publication's HTTP links also supplied 206 ZIP prefixes through its Globus host. The 9,959,805,908-byte drive_night_rain_0.zip contains metadata.yaml and a ROS2 .db3 file. Exclude it. The three sampled radar PCD headers in night_rain_2 contained `FIELDS x y z v`. No point-count value was captured, and the directory probe did not verify sensor/label synchronization or radar-to-LiDAR calibration. The original proposal's fourth-drive missing-radar assumption is suspended. [McMaster share](https://macdrive.mcmaster.ca/d/2d54f23bc41f48bd9a2d/) · [FRDR publication](https://doi.org/10.20383/103.01024)

**Private reuse was verified in consumer version 4.** The following diagnostic describes the earlier MCP-only attempts. The producer saved intake_probe.json and pilot_manifest.json, but the consumer initially had zero attached inputs.

```text
kagglehub.notebook_output_download("izhannasir/dsert-cmht-intake-check-20261205/versions/1")
New Notebooks cannot be attached in non-interactive sessions. Version [1] requested, found no versions attached, for Notebook [izhannasir/dsert-cmht-intake-check-20261205].
```

The collaborator attached the private producer in the Kaggle UI and reported naming the run “Run by Izhan”. MCP's label lookup did not resolve that string. Version 4 completed with the expected producer in its metadata. Its own log reports an attached-input read and SHA-256 b7098079146c92ee6b8001dd1e161fc3ae31975c73cfedaf3e2a250b2b84a674, identical to the saved manifest. Preserve this version and use its mount check in future consumers. [Verified consumer v4](https://www.kaggle.com/code/izhannasir/dsert-cmht-source-check-20261205?scriptVersionId=378536505)

## Recovery and accelerator checks · 2026-12-05

GitHub main and private Kaggle progress snapshot v1 contain the notebook sources and planning records at commit `2f80c0b3fd270be783808e31d95f012e81ca4732`. Kaggle verified the archive checksum and every ZIP member. The receipt records the immutable version ID, digest and 14 files. At milestone end push the small run records and generate a new private snapshot of the pushed revision. [First verified snapshot](https://www.kaggle.com/code/izhannasir/dsert-cmht-progress-snapshots?scriptVersionId=378539002) · [Recovery and hardware receipt](runs/progress-backup-20261205/verification.json)

The A100 notebook request was accepted, but yielded no hardware report during the short allocation check. Cancellation was acknowledged. The T4 request provisioned two Tesla T4 GPUs, each with 15,360 MiB, compute capability 7.5. An FP32 operation completed on each device in the stock Kaggle image. Quota immediately afterward showed 26.612 GPU seconds used and zero reserved. Request `NvidiaTeslaT4` as the verified fallback, and check stronger available shapes when detector work is authorized. Select the fastest compatible configuration by measured frames/s and update time with precision held fixed. The pinned legacy stack and detector have not been benchmarked. [T4 hardware probe](https://www.kaggle.com/code/izhannasir/dsert-cmht-t4-availability?scriptVersionId=378539774)
