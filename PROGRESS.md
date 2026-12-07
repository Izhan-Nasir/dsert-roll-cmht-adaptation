# Project progress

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

## 2026-12-06 - Local toolchain verification

Sameer's local WSL2 environment successfully provisioned
Python 3.6.15, GCC/G++ 9.5.0 and CUDA Toolkit 11.1.1.

CPU compilation, environment restoration and the CUDA
kernel verification passed. The CUDA probe was compiled
for sm_86 and executed on an RTX 3080.

Evidence: runs/local-toolchain-20261206/summary.json

Detector compilation, checkpoint loading and real-frame
FP32 inference remain pending.

## 2026-12-06 - Local detector build v1

Build exit code: 1.

Passed:
- Pinned upstream checkout.
- PyTorch 1.10.0+cu111 installation.
- torchvision 0.11.0+cu111 installation.
- PyTorch CUDA tensor verification.
- spconv and Waymo package installation.

Failure:
- Original project requirements.
- pycocotools and SharedArray wheel compilation.
- Missing crypt.h referenced by Python.h.

Additional compatibility concerns:
- CUDA 11.3 torch_scatter wheel selected.
- Yanked protobuf 4.21.0 selected.

Evidence: runs/local-detector-build-v1/build.log

No detector inference or training performed.

## 2026-12-06 - Local detector diagnostic retry

- Installed libxcrypt 4.4.38.
- Recovered missing crypt.h.
- Python header compilation passed (exit 0).
- Requirements retry failed with HTTP 404 for the
  proposed CUDA 11.1 torch_scatter wheel URL.
- Existing package dependency check passed.
- Remaining requirements were not installed.

Proposed repair:
Compile torch_scatter 2.0.9 from source using
the verified CUDA 11.1.1 and GCC 9.5.0 toolchain.

Evidence: runs/local-detector-retry-v1/

## 2026-12-06 - torch_scatter source build v1

Source: torch_scatter 2.0.9, SHA-256 verified.
Build exit code: 1.

Host C++ compilation progressed successfully.
CUDA compilation failed in segment_csr_cuda.cu.

Error:
linux/types.h: expected initializer before __s128.

Suspected cause:
Legacy NVCC 11.1 incompatibility with modern
Conda Linux 6.12 development headers.

Evidence: runs/local-scatter-build-v1/

No detector inference or training performed.

## 2026-12-06 - Local sysroot compatibility repair

Changed isolated compiler development packages:
- kernel-headers_linux-64: 6.12.0 -> 3.10.0
- sysroot_linux-64: 2.39 -> 2.17

Previously failing CUDA header probe now passes.

Regression tests passed:
- Python and SSL.
- Python header compilation.
- Native CUDA compilation and execution.
- PyTorch CUDA execution.
- pip dependency integrity.

Evidence: runs/local-sysroot-repair-v1/

Full torch_scatter compilation remains pending.

## 2026-12-06 - torch_scatter source build v2

The existing v2 log shows that NVCC compiled the previously failing
segment_csr_cuda.cu for sm_86. The first shared-library link failed
with linker exit status 1 and pip reported wheel build failure.
The enclosing build exit code was absent from the log.

Python's distutils passed --sysroot=/ to ld. The selected glibc 2.17
libpthread linker script's absolute entries were then resolved against
the WSL root. A standalone shared-library probe reproduced the failure.
A build-local LDFLAGS sysroot override passed the link and dynamic-load
probe with the original PyTorch and CUDA link libraries.

No dependencies changed during diagnosis. The next full build awaits
approval. Wheel installation and CPU/CUDA scatter checks remain pending.

Evidence: [v2 build and linker probe](runs/local-scatter-build-v2/README.md).

## 2026-12-06 - torch_scatter 2.0.9 installed and verified locally

Build v3 passed with exit code 0 in 5m10.607s. The approved
build-local linker sysroot override resolved the v2 pthread link error.
The build used the verified source archive, pinned PyTorch 1.10.0+cu111,
CUDA 11.1.1, GCC/G++ 9.5.0, and sm_86.

- Wheel: torch_scatter-2.0.9-cp36-cp36m-linux_x86_64.whl
- Size: 1,776,588 bytes
- SHA-256: b5839db81c47280bbfc316f3356e54317063589bab708ffe407b0d661b576621
- Installed from the local wheel with --no-index and --no-deps.
- CPU and RTX 3080 CUDA scatter_add returned 3.0.
- Native scatter_max returned value 2.0 at index 1 on CPU and CUDA.
- pip check and the PyTorch CUDA tensor smoke test passed.
- Package inventory changed only by the addition of torch_scatter 2.0.9.

All torch_scatter acceptance checks passed. Evidence:
[build log](runs/local-scatter-build-v3/build.log) and
[verification log](runs/local-scatter-build-v3/verification.log).

## 2026-12-06 - Local detector requirements resumed

The requirements install exited 0 in 1m26.559s at upstream commit
158d3e1dce94ce804405ffbc2291351231431541. The install used the existing
protobuf 3.19.6 constraint and v3 compiler/linker configuration. A
derived requirements file omitted the installed torch_scatter. An
inventory constraint protected all preinstalled versions. Pip added 35
distributions and removed or changed none.

pycocotools 2.0.7 and SharedArray 3.2.4 built from source and passed
mask encode/decode and shared-memory create/attach checks. TensorBoardX
2.6 wrote an event read back with protobuf 3.19.6. pip check passed.
CPU and CUDA scatter_add returned 3.0, native scatter_max returned
2.0 at index 1, and the RTX 3080 PyTorch smoke passed.

The next stage awaits approval. al3d_det declares spconv, while the
pinned CUDA distribution is named spconv-cu111. The build proposal
records how to suppress the develop command's dependency fetch while
validating the actual CUDA package and reporting the metadata mismatch.

[Install evidence](runs/local-requirements-resume-v1/install.log) ·
[Verification](runs/local-requirements-resume-v1/verification.log) ·
[Detector build plan](runs/local-requirements-resume-v1/detector-build-plan.md).

## 2026-12-06 - Local detector environment built and restore-tested

The approved local detector build and isolated restore completed with
exit code 0 at upstream revision
158d3e1dce94ce804405ffbc2291351231431541. The pinned vision dependencies,
Swin, al3d_utils, al3d_det, and deformable attention passed. The full
pip check reports only the approved al3d_det metadata requirement on
spconv. The pinned spconv-cu111 2.1.25 passed native sparse CUDA execution.

The live and restored environments passed PyTorch, CPU and CUDA scatter,
MMCV CUDA NMS, sparse convolution, detector IoU/NMS, ROI pooling,
PointNet2, DCN, and deformable attention forward/backward checks. In a
separate CPU process the Waymo native operator and pinned evaluator
passed a synthetic Vehicle perfect-box match at Level 1.

Archive: /home/khanh/dsert-build/detector-v2/dsert-detector-env-cuda111-sm86.tar.gz
(6,829,083,817 bytes).
SHA-256: 5281e91141368e6f0440382e075208494040966013c4b679d18fc845c717c956.
The archive and exact member list remain outside Git. The restore matched
the pip inventory and verified that native libraries resolved through
the restored bind mounts. Total wall time was about 12m12s including
the corrected preflight check and archive/restore. No datasets,
checkpoints, real-frame inference or adaptation were used.

[Run evidence](runs/local-detector-build-v2/README.md).

## 2026-12-06 - Local source smoke inputs verified

The original pilot manifest was reproduced from pinned directory
metadata, matching the 125,544-byte digest for 352 frames across 22
sequences. Local acquisition was limited to Clear/2025_04_15_08_25_27
frame 67, its full sequence annotation, required metadata, and the
pinned pretrained checkpoint. The pinned validation split and selected
67–82 interval were confirmed.

All six source members matched receipt sizes and hashes, totaling
7,572,607 bytes. The left event voxel grid matched the original
float32 shape, 345,705 nonzeros, array digest, and 1,425,896-byte
compressed size. The 1,418,450,503-byte checkpoint matched the pinned
SHA-256.

The original dataset loader and collator prepared the five-modality
batch in the active compiled checkout. The inference launcher, checkpoint
coverage gate, and future default-overlay comparison are prepared.
The checkpoint was not deserialized and no real detector forward
was executed. The first forward awaits approval.

[Local source input record](runs/local-source-smoke-input-20261206-v1/README.md).

## 2026-12-06 - First real DSERT-RoLL source-frame forward passed

One batch-one FP32 evaluation forward on original frame 67 completed
with exit 0 and 0.740070 seconds synchronized forward time. All 1,320
checkpoint state entries matched the released model, with no missing,
unexpected or shape-incompatible keys. The calibrated five-modality
input contained one GT annotation. The detector emitted three valid
first-stage proposals and three finite final Vehicle detections. The
saved private artifact was re-read and checksum verified. Peak PyTorch
allocated and reserved memory were 700,635,648 and 828,375,040 bytes.

This is a source infrastructure smoke test. Default-overlay parity
remains pending. [Forward record](runs/local-source-forward-20261206-v1/README.md).

## 2026-12-06 - Default-overlay parity passed on source frame 67

Independent direct and default-overlay FP32 passes reproduced the saved
reference within rtol=1e-5 and atol=1e-6. Both had three proposals and
three Vehicle detections with identical ordered class IDs. Loaded state
and collated inputs were exact and the state remained byte-identical
after each pass. All five modalities ran. The active x_conv3 fusion
executed and the density-query path stayed disabled. The floating
outputs met tolerance and were not bit-identical across all runs.

The overlay defaults delegate to the released detector. Event and
radar suppression are disabled and await separate implementation and
test approval. [Parity evidence and suppression plan](runs/local-default-overlay-parity-20261206-v1/README.md).

## 2026-12-06 - Enabled source event and radar suppression verified

Independent S5, SE and SER tests on source frame 67 passed the bounded
missing-modality checks. Event file reads, encoder, projection and
attention were bypassed. The event feature slice was exactly zero on
both sides of the x_conv3 gate and in the isolated optional density-query
fixture. Radar file reads, processing and feature branches were bypassed
in SER; dense and all five sparse fusion inputs had exactly zero radar
channels, and all LiDAR coordinates were retained without radar sentinels.

S5 versus SE proposals retained three boxes, matching exact class IDs
and numeric tolerances. SER produced two proposals. The final results
were three, three and two Vehicle detections, respectively. State
digests and input controls passed. Post-change S5 passed the original
default-overlay parity comparator. No target inference or adaptation
was performed. [Run evidence](runs/local-suppression-verification-20261206-v1/README.md).

## 2026-12-06 - Bounded local CMHT conversion and geometry audit

All four original extracted archives reproduced the audited manifests,
covering 9,013 labels, 8,996 eligible IDs and 17 original
missing-thermal exclusions. All 12 geometry samples were acquired,
converted, visually audited and loaded on CPU in the pinned detector
pipeline. The range body total was 29,891,125 bytes plus small
reference metadata. Geometry reproduced two tilted cuboids in
night_rain_1 and maximum yaw-only displacement of 0.273708573 m.
Full rotation and audit fields remain private. Synthetic Waymo
fixtures passed. No target detector forward ran.

Night-drive time blocks remain blocked by absent extracted timestamps.
Doppler interpretation, full eligible tilt prevalence, scoring region
support and tilted-box treatment require review before scientific
evaluation. The approved dusk/night radar policy and matched SE/SER
controls remain in force.
[Audit evidence and proposed target commands](runs/local-cmht-geometry-20261206-v1/README.md).

## 2026-12-06 - Four approved CMHT target smoke forwards passed

Exactly one FP32 forward ran for dusk_clear_0/90, night_rain_0/0,
night_rain_1/0 and night_rain_2/326. Frozen checkpoint coverage and
state digests matched. Event bypass and exact zeros passed for all
four; radar bypass and exact zeros passed for the three night cases.
The dusk case retained radar as released, with its Doppler convention
still unverified. Proposal/final counts were 23/23, 20/20, 18/16 and
12/11. Private overlays and full-precision artifacts were saved with
checksums. The series completed in 99 seconds. No study AP was computed.

[Run evidence](runs/local-cmht-target-smoke-20261206-v1/README.md) ·
[Proposed label acquisition and scientific decisions](runs/local-cmht-target-smoke-20261206-v1/next-audits.md).

## 2026-12-06 - CMHT annotation index-only gate passed

All four central directories reproduced the frozen manifests, covering
9,013 original label IDs, 8,996 eligible IDs and the original 17 exclusions.
The bounded stage used 8,623,327 response-body bytes and no label payload.
The recommended offline plan is 20 zero-gap requests and 3,691,619
additional body bytes. The full label audit, scientific decisions and
persistent-model benchmark are prepared and await separate approval.

[Index and range plan evidence](runs/local-cmht-index-20261206-v1/README.md).

## 2026-12-06 - Full eligible CMHT label-only audit complete

The 20 zero-gap ranges retrieved exactly the frozen 8,996 files.
CRC, expected size and SHA-256 reconciled for each member. The
original 17 exclusions remain. Cumulative verified response bodies
were 12,314,946 bytes including prior index transfer; the authorized
extraction and prepared audit exited 0 in 27.72 s. No sensor payload
or detector execution occurred.

The eligible labels contain 18,885 annotations and 18,162 mapped
Vehicles. The proposed common region contains 6,648 mapped Vehicles.
There are 965 tilted Vehicles overall and 252 in the proposed region,
using max absolute roll/pitch > 1e-6 rad. In-region per-box maximum
corner displacement has p99 0.0822 m and max 0.2700 m. Complete
distributions, empty frames and region-rule counts are in the audit.
No evaluation treatment was finalized.

[Audit evidence](runs/local-cmht-full-label-audit-20261206-v1/README.md).

## 2026-12-06 - Persistent-model CMHT throughput benchmark passed

Both approved variants completed all 32 single-frame forwards in the
same order, with one resident model per variant and exact per-frame
suppression checks. All outputs passed the existing tolerances against
the independent references and frozen state digests matched. Depth
two achieved 6.27 versus 5.94 audited steady frames/s (+5.6%) and
0.602 versus 0.524 full-process frames/s (+14.8%) in this run.
Steady device compute averaged about 51–52% over only two seconds per
variant, too short to establish sustained utilization. No samples in
the measured steady windows reached 80%. Production estimates remain
conditional on representative I/O and the unchanged scientific gates.

[Benchmark evidence](runs/local-cmht-throughput-20261206-v1/README.md).

## 2026-12-06 - Source labels audited and scoring proposal prepared

The bounded source acquisition transferred 3,077,267 HTTP body bytes
and verified 22 pinned sequence labels, including one reused file.
The audit matched every original selected ID and all five recorded sensor
paths for the 352-frame pilot. It found 519 Vehicles and 80 Pedestrians,
with 504 Vehicles in the proposed region and 64 frames without eligible
Vehicle GT. Original difficulty was absent in both releases. The CMHT
population remains 8,996 frames with 17 recorded exclusions.

The label-only support comparison brackets the proposed region and
quantifies calibration footprints without assuming complete annotation.
The approval draft specifies yaw-only primary evaluation, a paired
tilt-tail diagnostic with all GT retained, and frame-count bootstrap
blocks. Scientific decisions remain pending. The offline bulk proposal
selects 17,413,943,875 network body bytes across eleven shards and leaves
unused night radar out. Measured Windows D: free space was 290,450,735,104
bytes. No bulk sensor transfer, detector forward, evaluation or training
was performed. The local milestone allowlist is ready for review.

[Audit and scientific proposal](runs/local-source-annotation-contract-20261206-v1/README.md)
[Bulk acquisition budget](runs/local-source-annotation-contract-20261206-v1/bulk-acquisition-proposal.md)
[Milestone review](runs/local-source-annotation-contract-20261206-v1/milestone-review.md)

## 2026-12-06 - Approved scoring contract sealed

The approved contract records exact membership digests, the checkpoint
identity, the original folds and contrasts, and all metric, tilt,
bootstrap, coverage and modality decisions. The accompanying checksum
was generated and verified before any production forward.

[Contract checksum](runs/local-bulk-acquisition-20261206-v1/scoring-contract-v1.sha256)

## 2026-12-06 - Local milestone committed and bulk acquisition stopped

Local commit `4e64b1123d31aaf218847db5cb9bed27fec20acb` on
`sameer/full-study` records the sealed contract and reviewed evidence.
Acquisition stopped in source shard 1 after finding that the installed
HTTP client reads redirect bodies outside the initial byte meter.
The meter recorded 341,712,201 bytes with a 1,058,617-byte reservation.
The actual cumulative total is unverified. An offline audit rechecked
359 raw members and 64 event grids for four complete source sequences.
Zero shards were sealed and no target acquisition started. The
corrected runner passed eleven offline fixtures and is held at the
accounting gate. The four production dry plans match the 10,052 frozen
frame-forwards. No forward was executed.

[Stop record](runs/local-bulk-acquisition-20261206-v1/accounting-stop.md)
[Partial measurements](runs/local-bulk-acquisition-20261206-v1/partial-summary.json)
[Production plan](runs/local-bulk-acquisition-20261206-v1/production-plan.md)

## 2026-12-06 - Corrected byte meter verified live and acquisition resumed

Reverified the previous private partial inventory. The repriced payload
was 17,072,363,545 bytes, leaving 427,636,455 bytes for response overhead
under the approved prospective cap. Twelve offline fixtures passed.
The live check retrieved one required thermal member and verified its
190,090-byte pinned LFS object, plus a metered 1,080-byte redirect.
Both responses reconcile to the prospective ledger. The member is kept
for the incomplete first shard. Both Windows D: and WSL free space
were verified before the live request and monitored during the run.

[Offline fixtures](runs/local-bulk-acquisition-20261206-v1/resume-fixtures.log)
[Live receipt](runs/local-bulk-acquisition-20261206-v1/resume-live.json)

Both source shards sealed and a fresh consumer verified 352 original
frames and 352 FP32 event grids. The first target shard had a socket
read timeout after a host clock discontinuity. The prospective ledger
settled cleanly and the continuation verified both sealed source
shards and existing target members. Only missing target ranges were
requested. Active time is charged conservatively across attempts.

[Transport recovery record](runs/local-bulk-acquisition-20261206-v1/transport-recovery.md)

The original two-worker phase finished downloading shard 6 at 0.538 MB/s
but stopped on a non-Vehicle original class. Retaining unmapped
original names allowed offline conversion, fresh-consumer verification
and a clean boundary at shard 6. It used no additional HTTP bodies.
The approved four-worker stage then opened shard 7. A fail-closed
boundary guard prevents that in-memory runner opening shard 8 before
the approved 16-worker switch.

[Two-worker download measured baseline](runs/local-bulk-acquisition-20261206-v1/two-worker-rate.json)

## 2026-12-06 - All eleven bulk-acquisition shards sealed

A fresh consumer validated all eleven sealed shards, all 352 source
frames and their 352 finite FP32 event grids, and all 8,996 eligible
CMHT frames with the original 17 exclusions. CMHT counts are 3,377 dusk,
3,108 night rain 0, 1,864 night rain 1 and 647 night rain 2. The
final check compared converted label records with the original classes,
boxes and rotations and checked radar/event path selection.

The unchanged prospective ledger closed at 17,084,886,319 response-body
bytes, leaving 415,113,681 bytes. The original prefix remains separately
recorded at 341,712,201 metered bytes, a 1,058,617-byte in-flight
reservation and unknown redirect bytes. The combined active-time charge
was 16,527.95 seconds, including a conservative allowance for the
host-discontinuity attempt. The successful conversion and event-grid
verification timers sum to 700.279 seconds. Aggregate unique allocated
shard storage was 39,979,511,808 bytes. Peak sampled shard storage plus
scratch and reserve was 6,219,678,848 bytes.

Four workers sustained 0.881 MB/s over five minutes and 1.014 MB/s over
the whole shard 7 download. Sixteen sustained 3.372 MB/s in the
predeclared window. A TLS timeout in shard 10 exposed a handler naming
collision. After the fix, eight workers finished the remaining ranges
and the final shard without resetting the meter. All sixteen fixtures
passed after the retry fix.

The scoring contract checksum and original local milestone were
reverified. Production roster-only dry plans cover 10,052 frame-forwards
and retain the proposed 69-minute ceiling. No detector forward,
study AP, adaptation or training was run.

[Final population checks](runs/local-bulk-acquisition-20261206-v1/final-population.json)
[Final storage and time](runs/local-bulk-acquisition-20261206-v1/final-resource-summary.json)
[Concurrency evidence](runs/local-bulk-acquisition-20261206-v1/concurrency-results.md)
[Production commands](runs/local-bulk-acquisition-20261206-v1/production-plan.md)

## 2026-12-06 - M3 stopped at S5/SE proposal equivalence

S5 sealed 352 predictions and SE verified 15 frames. SE frame 76 of
Clear/2025_04_01_16_11_05 exceeded the approved elementwise proposal
tolerance. The one bounded depth-zero attempt repeated the same
coordinate discrepancy. Prediction checksums and diagnostic tensors
are preserved privately. No verified frame was repeated, and SER and
CMHT did not start. No study AP or training ran.

The pinned Waymo CPU fixtures passed. The bootstrap block sampler,
timing gate, deterministic neutral example selection, private render
script and post-M3 A3/A4 parameter recipe are prepared. The next
request is a bounded stage-level diagnostic on frame 76, followed by
a decision on scientific execution if the integrity failure persists.

[M3 stop and recovery evidence](runs/local-m3-20261206-v1/README.md)

## 2026-12-06 - Frame 76 proposal divergence localized

Two approved diagnostic forwards completed in 25.00 seconds. Raw
range inputs, shared calibration and preprocessing, voxel coordinates
and counts agreed exactly. The first range divergence was the LiDAR
FP32 scatter mean. Offline permutations of the three captured inputs
reproduced both means exactly. NMS and ordered proposal classes agreed
with ten proposals per mode. One box value exceeded tolerance.
Diagnostic S5 also failed the same-mode check against the sealed S5
reference. All 367 production artifacts remain preserved.

[Tensor comparison](runs/local-m3-frame76-diagnostic-20261206-v1/comparison.json)
[Operator evidence](runs/local-m3-frame76-diagnostic-20261206-v1/operator-evidence.log)

## 2026-12-06 - Fixed-order LiDAR mean verified on two source frames

All synthetic fixtures matched the independent FP32 reference across
eight repetitions. Six approved forwards completed in 50.80 seconds.
Corrected proposals were bitwise identical across frame-76 repetitions
and S5/SE comparisons on both frames. Frame 67 passed against both
native references. Frame 76 passed against instrumented native S5
but exceeded the established tolerance against sealed production S5
on one proposal box and one final box element in each corrected S5 run.
The frozen checkpoint digest matched before and after all six forwards.

The corrected reduction added about 89.27 ms and 2,489,344 B of peak
allocated memory on the captured frame-76 input. All original
predictions remain immutable. Production stays paused for review.

[Verification record](runs/local-fixed-voxel-20261206-v1/README.md)
[Draft execution amendment](runs/local-fixed-voxel-20261206-v1/numerical-amendment-draft.json)

## 2026-12-06 - M3 reconciled and M4 CPU preparation complete

Reopened the immutable native-shared-stage M3 seal, verified 26
receipts and 10,052 prediction artifacts, and checked all 352 paired
proposals for exact agreement. The complete sealed point estimates,
bootstrap and tilt results were recovered without rerunning them.
Formal confirmation of shared-stage v1 is still pending.

Implemented an opt-in native-objective A3/A4 path, fold-restricted
paired scheduling and integrity-checked checkpoint save/restore.
CPU checks passed against the original checkpoint entries and a
matching synthetic module, and found no retained sensor hash overlap
between drives. Zero backward passes and optimizer updates. The next
execution is bounded feasibility after the two approvals.

[M3 reconciliation](runs/local-m3-reconciliation-20261206-v1/README.md)
[M4 preparation](runs/local-m4-preparation-20261206-v1/README.md)

## 2026-12-06 - Bounded A3/A4 GPU feasibility passed

The single approved run completed four actual backward passes and
one optimizer update for each method on the same four train-only
frames, holding out night_rain_0. A3 updated 73,728 selected weights
and A4 trained 3,072 factors. A4 zero-init prediction parity passed.
All intended effective matrices moved, losses and gradients were
finite, and frozen parameter and buffer hashes matched. Actual
training hooks verified event and night radar suppression, with
dusk radar retained. Both checkpoints reopened and verified in
fresh processes. No production training or repeat M3 work ran.

The conservative eight-fit planning ceiling is 152 minutes including
checkpointing, verification and 20% contingency. Production requires
separate approval.

[Feasibility and production proposal](runs/local-m4-feasibility-20261206-v1/README.md)

## 2026-12-06 - Production M4 launched

The first 64-update training chunk verified in 102.33 seconds.
The initial conservative projection was 75.89 minutes for all eight
serial fits, within the approved 152-minute ceiling. The held-out
launcher dry plan covers 17,992 frames and remains execution-gated.

## 2026-12-06 - Production M4 complete

All eight serial A3/A4 fits completed, verifying 2,048 optimizer
updates and 8,192 train-only exposures. All 32 checkpoints passed
fresh-process restoration and per-fold schedules remained paired.
Frozen state, gradients, modality suppression and fold integrity
checks passed. Training and restore time totaled 61.62 minutes.
Peak total device memory was 8,350 MiB, peak process RSS was 8.12 GiB
and measured steady GPU utilization averaged 36.10%. No retry or
failure occurred. The immutable M3 seal was rechecked.

[Production results](runs/local-m4-production-20261206-v1/README.md)
[Training curves](runs/local-m4-production-20261206-v1/loss-curves.png)
[Held-out inference plan](runs/local-m4-production-20261206-v1/heldout-plan.md)

## 2026-12-06 - Adapted held-out inference in progress

Reopened the M3 seal and verified the eight fixed update-256
checkpoint hashes, fold/method identities, names and counts,
restoration and paired train-only schedules. A3 finished the
complete target roster of 8,996 frames. A4 is running serially.
No scoring or training is part of this execution.

## 2026-12-06 - Adapted held-out inference sealed

All eight models finished and 17,992 predictions across 18
shards were rehashed and sealed. Each method used exactly the
8,996 M3 target frames. All 17 exclusions, the immutable M3
seal and 32 training checkpoints were verified and preserved.

Proposal counts, ordered class IDs, score tolerance and eligible
per-GT proposal recall matched the native frozen outputs. There
were 682 frames with strict ordered-box tolerance failures without
a count, class or per-GT recall change. All original sensor
suppression and frozen-state checks passed. Model process wall
time totaled 53.37 minutes. No retry was needed.

[Inference and seal record](runs/local-m4-heldout-20261206-v1/README.md)
[Recovery evaluation proposal](runs/local-m4-heldout-20261206-v1/recovery-plan.md)

## 2026-12-06 - M4 recovery inputs and CPU timing verified

Rehashed the adapted seal and all 17,992 predictions against the frozen
8,996-frame roster per method. Rehashed all 32 training checkpoints and
verified the eight final checkpoint associations. Verified the immutable
M3 archive and scoring contract v1. All evaluator fixtures, paired GT,
block inventories and 30 sealed source/frozen replicate comparisons passed.

The proposal audit found 682 strict ordered-box tolerance misses limited
to lateral center and yaw. Counts, ordered class IDs, score tolerances and
per-GT proposal recall passed. The corrected CPU timing process completed
in 92.80 seconds (616,512 KiB peak RSS). A preliminary path-capitalization
failure took 2.68 seconds and is preserved. Estimated production runtime
is 38 minutes before contingency, with a proposed 60-minute CPU ceiling.
Adapted scoring awaits scientific confirmation and execution approval.

[Timing, evidence and output plan](runs/local-m4-recovery-timing-20261206-v1/README.md)

## 2026-12-06 - Final paired M4 recovery evaluation sealed

The authorized CPU-only evaluation completed in 37:46.73, with
670,420 KiB peak RSS and exit status 0. Completed 1,000 draws per
block width at 50, 100 and 200 frames and verified all 22 source
and 549 target leave-one-unit cases. All primary recovery and
ratio replicates were valid. Verified the archive in a fresh process.

The equal-drive mean fell from 86.918 S5 AP to 59.134 frozen
target AP, a loss of 27.783 points. A3 reached 57.726 AP and A4
58.351 AP. Their paired mean recoveries were −1.408 [−2.542, −0.276]
and −0.783 [−1.284, −0.292] AP points. The direct A3−A4 difference
was −0.625 [−1.414, 0.151] AP points. Both methods fell below the
frozen mean and the paired interval for the method comparison includes
zero. A3 increased AP on night_rain_0 by 3.040 [0.323, 6.366] points.
Top-100 proposal recall was unchanged in all four held-out drives.
All results preserve the 682 documented proposal tolerance misses.

[Final tables](runs/local-m4-recovery-final-20261206-v1/tables.md) ·
[Execution and seal record](runs/local-m4-recovery-final-20261206-v1/README.md)

## 2026-12-07 - Original study packaged at M5

Reopened the four evidence sets and reconciled the final sealed values.
Generated 14 synchronized private scene comparisons in PNG and PDF,
two quantitative panels, and the reproduction and verification records.
No new model execution or bootstrap scoring was needed.

[M5 closure](runs/local-m5-final-20261206-v1/README.md)

## 2026-12-07 - A5 CPU audit completed on extension branch

A5 starts from the original checkpoint on a separate research branch.
Held-out night 0 was excluded from target inspection for this pilot. The
pinned architecture exposes 485,963 dense and 264,200 ROI convolution
parameters. Three private training-frame target views and CPU fixtures
verified the selected parameter roster and the native dense and ROI
loss gradients. No GPU forward or optimizer update ran.

GPU work is blocked pending a decision on 798 clamped out-of-map targets,
missing Bike supervision, and empty proposal padding. Preserve the
original scoring contract and all M3/M4/M5 records.

[A5 evidence and GPU diagnostic proposal](runs/local-a5-cpu-audit-20261207-v1/README.md)

## 2026-12-07 - A5 corrected CPU supervision

Verified corrected dense counts and the masked native head fixture.
The GPU memory preflight and scientific approval gates remain open.
[Correction record](runs/local-a5-cpu-audit-20261207-v1/corrections.md)

## 2026-12-07 - A5 first GPU probe halted at instrumentation gate

GPU preflight and initial checkpoint parity passed. The first dense-only
exposure stopped at the inherited ROI-dependent event verification hook.
No backward, weight updates, or restoration ran. See the preserved trace.

## 2026-12-07 - A5 phase-aware retry completed

Eight supervised updates and fresh checkpoint recovery passed. Fixed-frame localization changed in both directions. See the retry receipts.

## 2026-12-07 - A5 fixed nine-frame diagnostic complete

Completed 32 updates and 146 forwards. Proposal localization improved while AP and matches stayed flat and false positives increased. Both checkpoints restored.

## 2026-12-07 - A5 CPU ranking and sampler review complete

Native AP replay matched both endpoints. Prepared a nine-forward update-16 probe and optional trace. No new GPU work ran.

## 2026-12-07 - CPU domain-shift investigation

Completed frozen geometry, sparse support, model error and native oracle audits on the permitted development population. A7 and A6 proposals remain separately gated.

## 2026-12-07 - A7 pilot complete and archived

Three CPU internal splits produced +0.203 equal-drive AP with −1.077 on dusk. The prespecified gate failed. The A6 hooks, 24-frame-forward roster and thinning proposal are ready for separate review.

## 2026-12-07 - A6 frozen features and paired thinning complete

All 24 frozen and 12 thinned forwards passed. Thinning reduced proposal localization on every paired source frame in both modality conditions. Prefer a reviewed density-aware training proposal.
