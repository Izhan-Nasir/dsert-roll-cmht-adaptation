# Decisions and proposed study

Preserve original roll and pitch in the target annotation audit. Measure tilt prevalence and yaw-only corner displacement on eligible Vehicle labels before finalizing how to score tilted boxes. Retain the approved frame set. The 12-frame geometry sample found two tilted cuboids and does not estimate their prevalence. [Geometry evidence](runs/cmht-geometry-check/summary.json)

## Unblocking the first frozen forward

Run input conversion and legacy environment preparation as separate private CPU producers. The first producer must decode real data from the validation pilot with the pinned preprocessor. The second must archive the Python/GCC prefix and restore it at the same path, then run Python and compile and execute a native C++ program from the restored prefix. These are acceptance checks for reusable inputs to the GPU job. Preserve the current detector build v2 in case its allocation succeeds. Before launching a successor, verify the mounted producer receipts and reuse successful stages. Keep GPU execution for the compiled CUDA test, the detector extensions that require a visible device, and the frozen forward. The first scientific result still requires loading the released weights and scoring the frozen detector. If GPU allocation remains unavailable, continue CPU conversion and evaluator work and bring any proposed platform change to Izhan.

Izhan approved a session-local toolkit and compiler for the detector retry. Build v2 requests the same T4 shape and one-hour ceiling as v1, uses the NVIDIA 11.1.1 toolkit-only installer and a conda-forge GCC 9 toolchain, and checks compiled kernel execution before proceeding to detector setup. The 24 GB temporary-space check is a staging allowance for this attempt. All large files stay inside Kaggle.

The combined detector build used the previously verified T4 shape with an execution ceiling of one hour. Version 1 reached the GPU toolchain check and stopped on nvcc 13.0.88. For the next build, prefer provisioning CUDA 11.1 and a compatible GCC inside Kaggle temporary storage, keeping the existing driver. Validate the compiler pair with a small kernel launch before installing the detector. Another option is an accessible Kaggle runtime already carrying the legacy toolchain. Its availability is unverified. [Build evidence](runs/detector-build-v1/summary.json) · [NVIDIA toolkit archive](https://developer.nvidia.com/cuda-11.1.1-download-archive)

## Build decision after the wheel inventory

Proceed directly to preparing the private Kaggle build at Izhan's request. Put the GPU, CUDA toolkit, compiler and free-space checks at the start of the build notebook. Stop before package installation if a required check fails. Stage the Torch wheel first and release its transient archive after successful installation. Seven measured binary wheels occupy 6.31 GB expanded. The actual build volume must also accommodate Python, additional dependencies, compile scratch and any exported environment. The frozen source smoke remains the next detector milestone.

## Earlier environment build decision after the CPU preflight

Target the released Python 3.6, PyTorch 1.10.0+cu111 and CUDA 11.1 stack in an isolated Kaggle environment. Preserve the released detector and evaluator. The pinned utility and detection packages use PyTorch CUDAExtension. The deformable-attention setup selects its CUDA implementation only with a visible CUDA device and CUDA_HOME. Compile and test on a verified compatible GPU. The evaluator imports TensorFlow and Waymo, so include their native-op fixture in acceptance. [Deformable-attention setup](https://github.com/Chohoonhee/DSERT-RoLL-3DOD/blob/158d3e1dce94ce804405ffbc2291351231431541/detection/al3d_det/models/ops/setup.py)

**Next bounded check for Sol.** Use one private T4 allocation, the previously verified shape, with a five-minute session timeout. Record driver, compute capability, installed toolkit paths, nvcc version, available host compilers, free space on working and temporary volumes, and the Python environment bootstrap tools. Verify what the executable named mamba actually implements. On CPU, read wheel ZIP directories using bounded HTTPS ranges to estimate expanded sizes, and inspect dependency metadata for Python 3.6, Torch, torchvision, MMCV, spconv/cumm, TensorFlow and Waymo. Record unresolved packages and version constraints. Only small reports are needed. Keep datasets and weights out of these checks.

**Budget before building.** Torch and MMCV wheels alone total 2,195,650,124 compressed bytes. Model peak as installed files plus the largest overlapping download, extraction, compile scratch and any simultaneously staged environment archive. Track peak per filesystem and serialized output separately. Check actual free space at launch. Apply the existing 8 GB acquisition cap to data producers. Do not use the CPU run’s 20.94 GB free as a GPU storage guarantee. Five minutes is a diagnostic ceiling. Full build time and peak bytes remain unmeasured. Return to Astra with the inventory and estimate before requesting a long build. If compatible compiler/toolkit or disk headroom is missing, report the exact deficit before changing the stack. [CPU preflight evidence](runs/legacy-environment-preflight-20261205/summary.json)

**Current decision, 2026-12-05.** Izhan approved keeping radar for dusk, suppressing event and radar on all three night drives, using the matched SER source control, and freezing the 8,996 complete IDs for both frozen and adapted evaluation. Preserve all 17 missing-thermal exclusions with reason codes. Earlier conditional language below documents the original proposal. The scoring contract, adaptation recipe, bulk acquisition and long-run budgets still need sign-off.

## Research questions and measurements

Use Vehicle 3D average precision (AP) in percentage points. Each symbol below represents an AP computed from saved frame-level boxes and scores. Positive degradation means a loss. Positive recovery means an improvement.

| Question and hypothesis | Proposed measurement | Claim supported |
|---|---|---|
| How much performance is lost on CMHT? Expect a positive total drop, with substantial drive variation. | Measure the frozen five-input checkpoint on the source pilot (S5), the same frames with event suppressed (SE), and each target drive with event suppressed (Z_d). Primary end point is S5 − Z_d for each drive. | Transfer loss of this checkpoint from this pilot to each observed drive. |
| How much loss is already visible when event is suppressed on source? Expect S5 − SE to be positive, and residual loss on at least some drives. | For each drive with usable radar show S5 − SE and SE − Z_d beside their sum. A third source pass with both event and radar suppressed (SER) is justified only for an approved, genuinely radar-unusable target condition. | Within-source interventions and a remaining cross-dataset difference. Target event benefit is unidentifiable. Scene mix, labels, observability, timing and sensor geometry can all contribute to the residual. |
| How much can A3 and A4 recover on an unseen drive? Expect positive recovery on at least some drives. A4 should use fewer trainable parameters. | For each held-out drive and method m report A_m,d, its matched frozen Z_d, recovery A_m,d − Z_d, and remaining gap S5 − A_m,d. Compare A3 and A4 on paired drives and frames. | Recovery under two prespecified update rules and their common training budget. Which method has larger AP is an empirical question. |

**Original radar proposal before the audit.** The original MacDrive archive for night_rain_2 has 671 radar PCD files. Its directory listing and three sampled PCD headers contradict the brief's missing-file premise. The next data audit must establish valid returns, frame association, timing and a documented extrinsic. I recommend using event suppression alone on all drives whose radar passes these checks. A drive with unusable radar would require an explicitly approved missing-radar treatment on both source and target. The proposed extra source pass is on hold.

## Scoring contract and sampling uncertainty

- Apply one class map before evaluation. Car, Truck, Van, Bus and LongVehicle map to Vehicle. Pedestrian is retained for counts and failure review. Bike has no target counterpart. Preserve the pretrained class heads at inference. The primary score includes Vehicle predictions and GT only. Report per-drive GT, prediction, frame and empty-frame counts.
- Proposed common region uses box centers in the LiDAR frame, forward azimuth within ±35° and horizontal radius at most 70.0 m, inclusive. Apply exactly the same mask to predictions and GT before calling the pinned Waymo wrapper, with its optional FOV filter off. Its internal <70.5 m guard then includes every eligible box. Check that both releases label this region and record the counts removed by each rule. A narrower calibrated camera or thermal FOV can affect performance within the region. If annotation support differs materially, bring the footprint and evidence back for approval before scoring.
- Use 3D Hungarian matching, Vehicle IoU 0.50, the same score cuts, NMS and frozen model score threshold on both domains. On evaluation copies assign all eligible GT raw difficulty zero, which the pinned wrapper maps to Level 1. Call the result **Vehicle AP, all eligible labels, Waymo Level-1 output**. This defines a common population across annotation schemes. Keep original difficulties, audit exclusion counts, and summarize actual LiDAR returns per GT before voxelization and synthetic sentinels. Apply no additional points-per-box cutoff. Denote empty GT as unestimable and positive GT with no detections as AP zero. Test both cases against the evaluator contract.
- Use the same frozen source reference for every drive, pooling eligible source frames on a fixed pilot manifest. Score target drives individually. Give an equal-drive mean as a secondary description of these four drives, with any radar-availability grouping decided from the data audit before inference. Always retain individual rows. The source sample and target drives do not share a pairing.
- Recompute AP from detections and GT in 1,000 bootstrap replicates with seed 2026. Resample whole source sequences (paired across source interventions) and contiguous 10-second time blocks within each target drive (paired across frozen, A3 and A4). Split at recording gaps, retain the partial terminal block, give duplicated frames new evaluator IDs, and reuse the same source draw across all four contrasts. Use percentile 95% intervals for each signed difference and for the fixed-drive mean. Check sensitivity to 5- and 20-second target blocks. If few independent blocks/sequences or many no-GT replicates give unstable bounds, show counts, valid replicate fraction and leave-one-unit sensitivity and flag the limitation. Training-seed variability and population-wide drive variability are outside these intervals.
- Absolute AP-point recovery is primary. Express percentage of loss recovered as 100 × (A_m,d − Z_d)/(S5 − Z_d) only when the estimated drop and its full interval are positive. Compute its interval jointly on the same replicates and flag unstable denominators. Preserve negative recovery and values above 100%. Intervals spanning zero leave direction unresolved.

## Adaptation protocol

Use four leave-one-drive-out folds. Hold out each of `dusk_clear_0`, `night_rain_0`, `night_rain_1` and `night_rain_2` once. Train on the other three drives only. Seal splits, projections to update, schedule, score threshold and case-selection rule before reviewing target predictions. The compulsory zero-shot results will be visible before training. Prevent leakage by fixing the recipes now, using a fixed final update and making no decisions from held-out AP. Check timestamps and file identities across folds for overlaps. If overlap is detected, halt for adjudication.

Use the same three weight matrices in both methods: the active deformable camera-fusion attention’s value and output projections and the second shared 1×1 convolution of the ROI head. This gives both methods access to camera integration and late box refinement while controlling placement. Both inherit the frozen range proposals. A cached class-agnostic Vehicle proposal recall at IoU 0.5, up to 100 proposals ranked by proposal score per frame, helps identify objects unavailable to the refinement stage.

| Recipe | Update | Cost to verify |
|---|---|---|
| A3 · partial fine-tuning | Train the full weights of those three projections, keeping biases, all remaining weights and normalization running statistics frozen. | From the config dimensions, 64² + 64² + 256² = 73,728 trainable weights. |
| A4 · low-rank updates | Keep the same original matrices frozen and learn additive rank-4 factors on them. Use alpha 4, one zero-initialized factor per pair and scale alpha/rank = 1. The effective update at initialization is exactly zero. | Expected 3,072 trainable weights. Confirm names, shapes, gradients and counts against the loaded checkpoint. |

Start each fold independently from the original checkpoint. Proposed matched budget is 256 optimizer updates, four frames per update by accumulation from batch one, AdamW with constant learning rate 0.0001, zero weight decay, seed 2026 and FP32. Use equal expected weight for each of the three training drives, identical frame order and augmentations for both methods, and a fold-scoped loader for random retries. Use only checked calibration-consistent augmentations, initially identity. Keep frozen normalization and stochastic layers in evaluation mode while enabling the loss/target-assignment path. Check finite losses, intended parameter changes and baseline equivalence at A4 initialization. Same schedule controls effort and tuning access. The results describe this one seed and budget. Eight fits answer the question without a hyperparameter sweep.

## Data, storage and Kaggle

- **Standing storage rule, authorized 2026-12-05.** All datasets, checkpoints, large files and operations that read them stay on Kaggle. MCP launches owner-private CPU download notebooks with internet enabled. The local workspace holds code, configs, manifests, logs, small metrics files and a few selected overlay figures. A local dataset/checkpoint download would require an explicit future exception. Retrieval uses individual, size-checked outputs. The default for predictions, environments, training states and entire output ZIPs is Kaggle-only.
- **DSERT-RoLL pilot.** Acquire exactly the files in the versioned dry-run manifest from `jeongyh98/DSERT-RoLL` at `a8e1162b1cc5c95e50ff2020d206af965758ddef`. Kaggle checked all 58 validation entries. Each selected sequence contributes a contiguous 16-frame window with matching numerical IDs in Livox, radar and all three left sensors. One label.pkl per sequence and the split file are included. The dry run selected 22 sequences, 352 frames and 1,783 files in all six weather folders, totaling **2,124,538,597 source bytes**. Generate event grids on Kaggle at the upstream defaults. The conservative peak with all grids and scratch allowance is **7,979,700,965 bytes** under the 8,000,000,000-byte acquisition cap. Preflight actual free space, enforce a byte ceiling as data arrives and compare manifest sizes/hashes. Exceeding a bound stops the producer. Save the verified raw subset, frame manifest and hashes as a private notebook output. Generate grids in disposable batches and clean each after its last verified consumer.
- **CMHT.** Read the four original extracted drives at the authors' MacDrive or FRDR from Kaggle. Preserve every eligible labeled frame and its original drive/time identity. All four archives together exceed a notebook's working-output allowance. Inspect ZIP central directories first, and group required LiDAR, radar where present, RGB, IR, labels and calibration by drive and contiguous frame range. Use HTTPS ranges to read selected members and write converted input incrementally, retaining metadata needed to verify timing and calibration. Preserve first/middle/last overlays per drive on Kaggle. Partition by estimated uncompressed and converted bytes, checking output plus peak scratch and reserve against the smaller of the 8 GB producer cap and measured free space. Save each completed shard with file counts, provenance and checksums under a distinct owner-private notebook/output ID. Mount the required shards read-only in training and evaluation. No drive-level split is changed by storage sharding. Confirm aggregate private storage headroom before launching all producers.
  The verified extracted containers are drive_dusk_clear_0.zip (7,283,020,768 bytes), drive_night_rain_0_bag.zip (8,789,376,433), drive_night_rain_1.zip (3,742,185,917) and drive_night_rain_2.zip (1,226,427,405). Total compressed bytes are 21,041,010,523 and all members expand to 34,419,285,395 bytes. MacDrive served ZIP directories and an individually checked JSON member for each. FRDR served ZIP prefix ranges. Select the night-rain-0 container by verified member layout. drive_night_rain_0.zip contains a ROS2 database. Validate synchronization and radar calibration independently of these file-level checks. [McMaster original release](https://macdrive.mcmaster.ca/d/2d54f23bc41f48bd9a2d/)
- **Checkpoint.** Stream `checkpoint_epoch_20.pth` directly from the original Hugging Face model at `04115e7b5a81a006b713c916309034ee2000c959` into an owner-only Kaggle output, separately from shareable code or results. The object reports 1,418,450,503 bytes. Compute the full SHA-256 during acquisition and require `0f248b0affdc0ff09333bd7c4cc751a2535299abb7491e8acd6340851d7dc034` before sealing or loading it. Reuse only in the owner's private notebooks. Training outputs hold allowed parameter deltas and their optimizer state. If privacy cannot be verified, fetch the file directly into ephemeral storage separately for each controlled run.
- **Persistence and cleanup.** Each producer seals its manifest into an immutable private output and subsequent jobs check its version and checksum. Track producer working bytes separately from cumulative private artifact storage. Use independent small producer sessions so an archive, its extracted copy and a complete converted copy never have to coexist. Clean only named run-created transient files after the matching checksums/pass records are durable, or discard their ephemeral session storage. Private inputs, completed outputs and user files retain the existing deletion/overwrite gates. A failed source or mount gets an exact operation, response and affected sizes plus a recommendation before any manual action.
  **Verified reuse.** Consumer v4 read the UI-attached private producer's manifest and matched its SHA-256. Attachments sent through MCP alone failed in the earlier tests. Verify every new consumer's mounted version and manifest before expensive processing.
- **Environment.** Feasibility was tested on CPU. After study approval measure GPU/RAM/disk and test the pinned Python 3.6 / CUDA 11.1 stack without Docker. A long build requires its own approval. Smoke-test imports, sparse/deformable ops and the Waymo evaluator. Cache and restore-test the ABI-matched environment privately.
- Quota snapshot is 30 available GPU hours. Use it as a ceiling. After a short timing sample, forecast each stage from measured frame counts × forward time and 8 × 256 × 4 × training time per frame, adding build, I/O, startup and 20% contingency. Reserve enough for the frozen measurement first. Ask separately before long runs, including a long environment build. If the estimate exceeds quota, recommend splitting the approved work across quota windows. Present any proposal to simplify the study separately.
- **Accelerator selection.** Request the fastest available CUDA configuration that passes the pinned build, FP32 equivalence and memory checks. A requested machine shape is provisional until the notebook reports actual devices. On the first authorized detector smoke run, record warm forward time per frame and, after the degradation lock, training time per optimizer update. For multiple GPUs, test independent evaluation shards with one frame per forward and verify prediction equivalence before using their aggregate throughput. Use CPU for saves, downloads and archive inspection. Kaggle lists some high-end shapes as restricted, and queue availability can change between sessions. [Kaggle accelerator options](https://github.com/Kaggle/kaggle-cli/blob/main/docs/kernels.md)
- **Milestone recovery.** Commit and push the notebook source, scripts, decision log and small run records after each milestone. Save a matching owner-private Kaggle progress-notebook version and verify its archive digest and file list against the pushed commit. Include the producer and consumer versions and hashes of private data, predictions and training checkpoints in their small run records; these large artifacts stay on Kaggle. The previously verified version remains the recovery point until the new version passes.
- Use immutable run IDs and bounded, independently saved notebook sessions. Save keyed prediction shards and training state at chunk boundaries (proposed every 64 updates), including trainable deltas, optimizer, RNG, sampler position, config and input hashes. Verify the previous session’s private outputs in a fresh session before a long run. Uncommitted working storage may vanish on crash, so the recovery unit is the last successfully exported chunk. Poll by version, check expected IDs and hashes, and skip only verified outputs. Keep raw samples, model and large artifacts out of the public repository.

## Milestones, acceptance and paper use

| Milestone | Pass before proceeding | Paper destination |
|---|---|---|
| M1 · reproducible inputs | First commit includes layout, .gitignore and these records. Source pin, checkpoint pointer, data revisions, storage manifest, clean split audit and four named folds are recorded. No skipped IDs. | Experimental setup, sensor/coverage table and provenance appendix. |
| M2 · environment and conversion | Unmodified detector forwards on a real source frame. Confirm hash, full relevant checkpoint coverage and deterministic default-overlay parity. Check synthetic box/camera round trips to numerical tolerance, BEV corners against author convention, RGB/thermal reprojections against the provided calibration/reference examples, Doppler and timing. Record finite outputs on source and a tiny sample from each target drive, zero event features, no event reads and unchanged stage-1 outputs under event suppression. If a missing-radar control is subsequently approved, it must pass the same feature and file-access checks. Evaluator fixtures must produce known answers. No model fitting in M2. | Methods, geometry figure and evaluation appendix. |
| M3 · primary degradation | Score the full and event-suppressed source states and all four target drives. Add an event-and-radar-suppressed source state only if approved following the radar audit. Seal IDs, predictions, counts, proposal recall, evaluator settings, signed contrasts and intervals. Publish the local immutable degradation record before any backward/update, even if the drop is zero or negative. | Primary results panel and drive-wise intervals. Recovery is marked pending until measured. |
| M4 · held-out recovery | Only after M3, smoke-test updates and memory for both methods. Run eight fits from fresh starts after quota approval. Confirm zero-initial A4 parity, frozen parameter/buffer integrity, observed gradients and identical held-out IDs for all comparisons. | Adaptation results panel, paired differences, trainable counts and compute. |
| M5 · analysis and paper package | Recompute tables from cached predictions. Include both degradation and recovery panels in each results summary. Verify counts, uncertainty, a null/negative result if observed, and paired BEV/RGB/thermal examples on the same frames. Archive failures and exact commands. | Abstract and introduction use two separate estimates. Related work positions the DSERT-RoLL benchmark, CMHT release and partial/low-rank adaptation. Methods/setup document controls and budgets. Results present the two panels. Ablations/analysis show suppression, missing radar and proposal recall. Limitations and conclusion address one checkpoint, one pilot, four confounded drives and one training seed. |

Qualitative selection is fixed before target inference. Use one time-based frame per drive as a neutral example, plus one documented proposal miss and one successful or failed refinement where available, showing the same scene for both methods. Use synthetic diagrams or data-cleared imagery for anything shared publicly.

## Repository and run layout after approval

| Path | Responsibility |
|---|---|
| `patches/`, `configs/` | Pinned upstream reference and opt-in patches, shared evaluator contract, fold manifests and adaptation settings. |
| `scripts/` | Kaggle pilot manifest, conversion and checks, training/evaluation entry points, checkpoint resume and analysis. |
| `notebooks/` | Two thin private launchers sourced from the repo, one for environment build/smoke and one parameterized by phase, fold and chunk. |
| `runs/<run-id>/`, `reports/` | Small immutable records, checksums, metrics and cleared figures. Record upstream/project revisions, full resolved config, checkpoint SHA-256, dataset revisions, split/frame manifest hashes, seed, actual GPU/driver/software, precision, counts, measured memory/time, parent run and pass/fail or negative outcome. |
| Root notes | Update progress, decisions and tool evidence at milestones. Confirm staged contents before pushing to the public remote. |

## Gates and fallbacks

Time-box the first reproducible failure to one short diagnostic retry. Log the exact command, traceback, resource use and affected milestone. For a legacy ABI or GPU-architecture failure, first establish which pinned component failed, then present the cost of repairing that build versus an approved compatible VM. For OOM at batch one, report peak memory and where it occurred. A consistent mixed-precision protocol or different backend needs a decision and, where appropriate, fresh comparable baselines. A failed geometry, annotation-support or parity check blocks AP reporting. A near-zero proposal recall is a scientific result after those checks pass.

Pending scientific decisions are the measurement contract, matched A3/A4 placement and the eight-fit budget. The private input test is complete. Long runs, bulk acquisition/persistence, manual actions, deletion of persistent data, result overwrites and scientific design changes retain their existing approval gates.

## Local execution exception — Sameer — 2026-12-06

Local execution and acquisition authorized by Sameer.
Runtime: Ubuntu 24.04 under WSL2, RTX 3080 (10 GB).
Branch: sameer/full-study.

Preserve the pinned detector, scientific methodology,
dataset manifests, FP32 protocol and reproducibility rules.
Long builds, bulk acquisition and adaptation budgets
retain their existing approval gates.

## 2026-12-06 - Local detector build approval

Sameer approved the initial local detector build.

- Runtime: Ubuntu 24.04 WSL2, RTX 3080.
- Execution ceiling: one hour.
- Parallel compilation jobs: 2.
- Reuse the verified Python, GCC and CUDA toolchain.
- Preserve the pinned upstream revision and dependencies.
- Stop and record the first failure.
- No bulk dataset acquisition or adaptation training.

## 2026-12-06 - torch_scatter source build approval

Sameer approved compiling torch_scatter 2.0.9
from the SHA-256 verified PyPI source distribution.

- Execution ceiling: 30 minutes.
- Maximum parallel compilation jobs: 2.
- Python: 3.6.15.
- PyTorch: 1.10.0+cu111.
- CUDA Toolkit: 11.1.1.
- GCC/G++: 9.5.0.
- GPU architecture: sm_86.
- Acceptance criterion: successful CUDA scatter execution.
- Stop and preserve evidence on failure.

No changes to scientific methodology.

## 2026-12-06 - Approved torch_scatter linker sysroot override

Sameer approved one v3 source build with the existing two-job limit
and 30-minute timeout. Append the Conda compiler's resolved sysroot
to LDFLAGS in the build subprocess. This directs GNU ld to the
pthread files referenced by the isolated glibc 2.17 linker script.
The build completed and the local wheel passed CPU and CUDA checks.
[Diagnosis](runs/local-scatter-build-v2/README.md) ·
[Build command](runs/local-scatter-build-v3/build.sh)

## 2026-12-06 - Approved local detector extension build and restore verification

Sameer approved the local detector build with a 90-minute ceiling
including archive and restore verification, and two parallel compiler jobs.
The original Swin develop command and setup_py.sh run in a separate
checkout at 158d3e1dce94ce804405ffbc2291351231431541, using the compiler,
include path, and linker sysroot verified during the scatter build.

Use the scoped setuptools develop no_deps option after checking the
declared build and runtime dependencies. The accepted exception is the
al3d_det requirement on the distribution name spconv when the pinned
spconv-cu111 2.1.25 supplies that import. Retain the full pip check
output and require an actual sparse CUDA convolution. Any other missing
or incompatible dependency remains a failure. No substitute distribution
or metadata modification is approved.

Keep the archive local and test the extracted files at the original
absolute paths in a private mount namespace. Require synthetic operator
checks and the pinned Waymo fixture in the restored runtime before
claiming recoverability. This authorization ends at infrastructure
verification.

## 2026-12-06 - Scoped local source-input acquisition

Sameer approved private local acquisition of original frame 67 of
Clear/2025_04_15_08_25_27, its sequence annotation and required metadata,
plus checkpoint_epoch_20.pth at the pinned model revision. The pilot
manifest recovery used metadata only. The downloaded files and grid
stay outside the research repository. This acquisition approval
preserves the approval gate for the first real forward.

## 2026-12-06 - Approved first real source-frame forward

Sameer approved one forward on source frame 67, batch one, using the
RTX 3080, five-minute ceiling, pinned checkpoint and released config.
The run used FP32 evaluation with autocast, TF32 and gradients disabled.
It produced the unmodified detector baseline artifact for future
independently verified default-overlay parity. This approval is exhausted.

## 2026-12-06 - Verified default-overlay behavior

Sameer approved the bounded parity comparison on the same verified
frame, checkpoint and released configuration. The external entry
point defaults to the original factory with both interventions off.
The saved baseline, its fresh repetition and the independent overlay
run passed the original numerical tolerances. Preserve exact class-ID,
state and input checks and report floating bit equality separately.
No enabled suppression or adaptation run is approved by this milestone.

## 2026-12-06 - Bounded enabled source suppression verification

Sameer approved serial S5, SE and SER tests on the verified source
frame and checkpoint, with original configuration, FP32 eval and a
combined ten-minute ceiling. Keep the three camera slots and remove
the event feature after its attention insertion point before gating.
For absent radar, preserve the learned dense and sparse fusion
projections, using zero radar channels and no radar-only sparse sites.
The intervention retains the approved matched SER source control
and target radar policy. No target execution was authorized.

## 2026-12-06 - Bounded CMHT conversion and geometry authorization

Sameer approved local verified range acquisition of the twelve original
geometry samples and small metadata, plus CPU conversion and evaluator
fixtures. This scope used the original extracted release and leaves
bulk acquisition and target inference gated.

The sample converter keeps native LiDAR coordinates, original CMHT
rotation/class provenance and released camera matrices. It presents
already aligned dusk radar without a second extrinsic transform and
omits the night radar input from target batches under the approved
policy. A single-frame local identity poses no claim of world pose.
Converted yaw-only boxes remain a detector interface candidate until
full tilt and scoring evidence is reviewed. Night bootstrap block
timing and the Doppler sign/unit interpretation are unresolved.

## 2026-12-06 - Approved four-frame CMHT detector smoke

Sameer approved exactly four serial single-frame FP32 forwards with
the existing checkpoint, pinned config, and approved modality policy.
The dusk result was diagnostic with the released radar values. The
approved forwards are complete. Bootstrap alternatives, full-label
acquisition, temporal and Doppler interpretation, and tilt/scoring
treatment remain separate decisions. No broader detector execution is
authorized.

## 2026-12-06 - Index-only CMHT label gate

Sameer approved retrieval of archive directory metadata only, capped
at 32 MB, two concurrent requests and five minutes. All four pinned
directories matched the frozen label manifests. Prefer the computed
zero-gap label plan with 20 ranges, retaining the frozen frame set.
Payload retrieval and scientific protocol or throughput changes remain
subject to separate approval.

## 2026-12-06 - Approved full eligible label-only audit

Sameer approved the 20 contiguous zero-gap ranges and the offline audit
within the recorded transfer, storage and execution ceilings. The
frozen frame population and all original rotations were retained.
Scientific scoring, timing, bootstrap and Doppler decisions remain
proposals. The persistent-model throughput benchmark requires
separate execution approval.

## 2026-12-06 - Bounded persistent inference benchmark

Sameer approved two serial variants on the four acquired target frames,
four passes each, one resident model per variant and a five-minute
combined ceiling. The per-frame modality policy was verified with
identical baseline tolerances and frozen state checks. Both variants
passed. Treat depth-two CPU prefetch as the candidate production
configuration and the no-prefetch route as the reference. Utilization
and throughput must be re-measured on representative approved input
before using the short benchmark as a sustained result. Scientific
scoring, tilt, difficulty, Doppler and bootstrap decisions remain open.

## 2026-12-06 - Accepted throughput configuration and pending scoring review

Sameer accepted the benchmark and retained depth-two CPU prefetch
provisionally, with no-prefetch as reference and fallback. The short
cached measurement did not establish sustained production utilization.
No additional benchmark was run.

Recommend ±35°/70 m inclusive in the original LiDAR coordinates for
released-label comparison. Comparable annotation completeness within
that region remains unverified. Keep yaw-only primary AP and review the
paired maximum-corner-displacement diagnostic with all GT retained.
Candidate ≥0.10 m tail membership is 55 boxes across four drives.
Original difficulty is absent in the audited releases. Common raw
difficulty zero and the Vehicle mapping remain approval items. Preserve
dusk raw Doppler values and recorded sensor policies. Dusk tick units,
night timestamps and radar velocity sign/unit comparability remain open.
The proposed bootstrap uses 1,000 draws at seed 2026 with paired 100-frame
blocks, 50/200-frame sensitivity and explicit recording gap handling.

The scientific contract, local acquisition envelope and milestone
commit all require review. Approval of scoring does not authorize data
transfer, inference, study AP or training.

[Scoring configuration](runs/local-source-annotation-contract-20261206-v1/scoring-proposal.json)
[Scientific evidence](runs/local-source-annotation-contract-20261206-v1/README.md)
[Bulk acquisition proposal](runs/local-source-annotation-contract-20261206-v1/bulk-acquisition-proposal.md)

## 2026-12-06 - Released-label scientific contract approved

Sameer approved scoring contract v1, with the original Vehicle mapping,
±35°/70 m region, pinned evaluator, yaw-only primary representation,
0.10 m paired tilt-tail diagnostic, and eligible-frame bootstrap.
Equivalent annotation completeness and support out to 70 m remain
unverified. The transfer comparison does not identify isolated modality,
weather, or lighting effects. A material support failure stops AP
reporting and returns for review. The region is frozen before accuracy
review. Dusk radar keeps its released numerical Doppler values, with
cross-release sign and unit equivalence unverified.

[Sealed contract](runs/local-bulk-acquisition-20261206-v1/scoring-contract-v1.json)
[Original A3/A4 proposal](runs/local-bulk-acquisition-20261206-v1/adaptation-recipe.md)

## 2026-12-06 - Bulk acquisition paused at the accounting gate

The approved envelope requires verifiable cumulative HTTP body bytes.
The initial Requests configuration could consume redirects before
metering. Acquisition was stopped before source shard 1 completed.
Preserve verified partial artifacts and the initial network ledger.
The verified redirect-meter correction does not recover the missing
historical byte count. Resume requires review of the cumulative
accounting basis. The scoring contract, populations and modality
policies are unchanged by the acquisition stop.

[Accounting evidence](runs/local-bulk-acquisition-20261206-v1/accounting-stop.md)

## 2026-12-06 - Prospective transfer accounting approved

Sameer approved a fresh 17,500,000,000-byte HTTP response-body ceiling.
The prior 341,712,201 metered bytes and the 1,058,617-byte in-flight
reservation remain separate. The reservation is capacity rather than
confirmed consumption. Prior redirect-body bytes remain unknown and
the original 18 GB cumulative ceiling cannot be certified. Preserve the
historical ledger and track newly consumed bodies in a separate ledger.
The combined acquisition/conversion time remains limited to six hours,
including the 254.66-second prior attempt. Other storage, modality and
scientific conditions are unchanged.

[Resumption preflight](runs/local-bulk-acquisition-20261206-v1/resume-preflight.json)
[Live transfer receipt](runs/local-bulk-acquisition-20261206-v1/resume-live.json)

## 2026-12-06 - CMHT download concurrency amendment

Sameer approved up to four request workers after completing and sealing
the current shard. Preserve the prospective meter, one active shard,
the original rosters and all caps. Return to two on repeated timeout,
rate limiting, accounting error or storage pressure. Four-worker
results must precede any review of higher concurrency.

The shard 6 converter encountered an original non-Vehicle class outside
its smoke-sample class map. Retain those original class names,
annotations and rotations while using the sealed mapping for the
approved classes. The pinned loader selects its native classes.
The scientific Vehicle mapping and scoring configuration are unchanged.

## 2026-12-06 - CMHT download limit increased to 16

Sameer approved up to sixteen concurrent requests only after the active
four-worker shard is sealed and reopened. Keep one active shard,
the serial verified converter, the same prospective ledger and all
original bounds. On provider throttling, repeated delivery failures,
memory pressure or comparable throughput regression, step down to eight,
four or two. Respect valid provider retry delays. The sealed scoring
contract and production inference approval gate are unchanged.

The sixteen-worker window measured 3.372 MB/s against 0.881 MB/s in
the four-worker window and 0.538 MB/s over a two-worker shard download.
The sample conditions differ in range-size mix. After a TLS timeout
and a corrected retry handler, the remaining work completed with eight
workers. This was an acquisition setting only. The approved scoring,
annotation scope, class mapping, modality policy and inference limits
remain unchanged. The historical unmetered redirect prefix remains
unknown. Production and study evaluation await explicit approval.

[Concurrency outcomes](runs/local-bulk-acquisition-20261206-v1/concurrency-results.md)

## 2026-12-06 - M3 proposal equivalence gate remains in force

The S5/SE paired comparison failed on source frame 76 at the original
rtol 1e-5 and atol 1e-6. The approved depth-zero fallback did not resolve
it. Keep sealed predictions and exact scientific tolerances. A
stage-level diagnostic requires review before further work. No
interpretation of transfer loss, uncertainty or training feasibility
is drawn from incomplete data.

## 2026-12-06 - Proposal drift localized to LiDAR voxel aggregation

The same-mode discrepancy, identical reduction inputs and exact
offline rounding witness support order-dependent CUDA sum rounding.
The diagnosis needs no further forward. Review a narrowly scoped
fixed-order FP32 LiDAR voxel reduction and its compatibility with
sealed results separately before resuming M3. The original contract
and tolerances remain in force.

[Diagnostic execution](runs/local-m3-frame76-diagnostic-20261206-v1/execute.log)

## 2026-12-06 - Fixed-order candidate requires native compatibility review

The approved candidate uses original filtered point-row order within
each LiDAR voxel. Internal proposal equivalence passed. Sealed native
frame-76 S5 compatibility failed under the existing tolerance, so
the correction remains opt-in and unapproved for production. Preserve
the original scoring contract and 367 prediction artifacts separately.
A proposed four-frame target check, a consistent execution version
and rebaselining are pending explicit review.

[Per-tensor comparisons](runs/local-fixed-voxel-20261206-v1/comparison.json)

## 2026-12-06 - Native shared-stage M3 seal verified, confirmation pending

The authoritative seal contains final numerical measurements under
native shared-stage v1. The paired source states share the pre-ROI
range features and proposals while camera and ROI processing are
separate. Equality is by construction. The historical independent
proposal failure and fixed-order failures are preserved. Do not infer
method approval from numerical completion. Confirm this protocol
explicitly and record approval outside the immutable seal before
authorizing bounded M4 execution. The eight-fit budget remains open.

## 2026-12-06 - Shared-stage confirmation and bounded M4 approval

Sameer confirmed native shared-stage v1 subject to the documented
scientific approval authority. Proposal equality is by construction.
The immutable M3 seal and historical numerical failures remain
preserved. The companion authorization applies only to the successful
one-update A3/A4 feasibility run. It does not authorize the eight
production fits or adapted study evaluation.

[Approval companion](runs/local-m4-feasibility-20261206-v1/approval.json)

## 2026-12-06 - Eight production M4 fits authorized

Sameer approved eight serial native-objective fits and a 152-minute
combined training ceiling. Preserve the sealed M3 results, exact
leave-one-drive-out schedules, 256 updates, 64-update checkpoint
cadence, FP32, original frozen checkpoint and fixed final selection.
Adapted held-out inference and study statistics require separate
approval. GPU utilization remains an operational objective.

The authorized eight fits completed and update 256 is the fixed
final checkpoint in every fold. The eight checkpoint restores
verified all 32 chunks. The 17,992-frame held-out inference stage
is separately gated. Proposed ceiling is 100 minutes based on
the frozen full-target measurements plus restore and contingency.
No adapted inference, AP or statistical evaluation was executed.

## 2026-12-06 - Adapted held-out inference approved

Sameer approved 17,992 adapted predictions within 100 minutes,
using only the fixed update-256 checkpoints. Keep the sealed
scientific contract and original exposures/exclusions. Check
ordered proposal tolerance separately from bitwise equality and
scientific changes to counts, class ordering and per-GT recall.
Preserve and report native numeric failures. Adapted study scoring
and the paired statistical run remain separately gated.

The eight adapted outputs passed roster, proposal-structure, recall,
modality and checkpoint gates. Preserve and report the 682 native
strict ordered-box tolerance failures and do not claim numerical
equivalence on the complete population. Keep all adapted outputs
independent from M3 predictions. The recovery timing sample and
study evaluation still require approval.

[Per-model comparison and resource record](runs/local-m4-heldout-20261206-v1/summary.json)

## 2026-12-06 - M4 recovery timing completed, adjudication pending

Sameer approved a five-minute CPU-only timing check. Fixtures and sampled
replay agreed with the sealed evaluation. Scientific review is still
required for the 682 ordered-box tolerance misses. Recommend keeping
the independent native A3 and A4 predictions, original thresholds and
tolerances, and disclosing the misses. Their lateral and yaw differences
did not change observed proposal counts, ordered classes or per-GT recall.
The cause of every miss has not been isolated. Shared-stage S5–SE proposal
equality remains by construction and independent full-forward failures
remain part of the record.

Full adapted evaluation remains unapproved. The 60-minute proposal
uses the sealed paired resampling design and unchanged scoring contract.
The full runner requires documented adjudication for the verified seal
and separately authorized scoring scope.

[Scientific adjudication proposal](runs/local-m4-recovery-timing-20261206-v1/adjudication.md)

## 2026-12-06 - Sealed independent predictions approved for final recovery

Sameer confirmed using the sealed independent adapted predictions
subject to the documented scientific approval authority and authorized
a 60-minute CPU-only evaluation. The approval record is separate from
the immutable input and measurement seals. Keep the 682 strict box
tolerance misses, unchanged proposal score tolerance and per-GT recall,
and unresolved per-discrepancy causes visible in the interpretation.
Keep shared-stage S5–SE equality by construction distinct from
independent full-forward compatibility.

The sealed analysis shows negative equal-drive recovery for both
methods across the three tested block widths. The primary paired
A3−A4 interval includes zero, so the data do not establish an
overall winner or equivalence. A4 used 3,072 trainable parameters
per fit versus 73,728 for A3. The large reduction in trainable
parameters did not establish an AP gain or faster measured execution.
Keep the scoring contract and scientific limitations unchanged.

[Approval and exact scope](runs/local-m4-recovery-final-20261206-v1/approval.json) ·
[Measurement and limitations](runs/local-m4-recovery-final-20261206-v1/README.md)

## 2026-12-07 - Original study findings preserved

Retain negative A3 and A4 recovery as the primary findings. Use the
prespecified frozen qualitative examples and disclose the supplemental
earliest failed-refinement example and fixed-cutoff exploratory matcher.
Keep renderings in private storage and preserve all immutable prior seals.

## 2026-12-07 - A5 exploratory branch and supervision gate

Preserve the original sealed study on `sameer/full-study`. Keep A5
opt-in, start from the released checkpoint, and freeze every component
outside the requested prediction convolutions. Freeze normalization and
dropout in both phases. Use original sensor suppression and preserve
the unchanged primary evaluator and scoring roster.

The CPU audit identified out-of-grid centers clipped into positives,
unsupported categories that contribute to background supervision, and
native zero-proposal padding as material risks. Hold all GPU work for
scientific resolution and a separate bounded authorization. No correction
to target assignment, loss policy or taxonomy was approved or enabled.

## 2026-12-07 - A5 CPU correction prepared for review

Keep center-validity, shared-cell ownership, Bike loss masking and
empty-proposal handling opt-in. Require review of background support
and separate execution approval before the bounded GPU run.

## 2026-12-07 - A5 diagnostic approval and halt

The approved supervision policies and 7,500 MiB memory threshold apply
only to the bounded learning diagnostic. On the failed integrity check,
stopped without a retry. Production background supervision remains open.

## 2026-12-07 - A5 retry scope closed

Keep the phase-aware A5 checker and preserve the original failed attempt. No further training or supervision-policy changes are authorized.

## 2026-12-07 - A5 controlled learning gate reviewed

Preserve the mixed learning result. Review ROI ranking and annotation support before any longer execution. No production or outer evaluation is authorized.

## 2026-12-07 - A5 phase isolation pending approval

Prioritize the dense-only checkpoint comparison. Preserve both measured joint endpoints and the native evaluator. Any trace or supervision amendment needs separate approval.

## 2026-12-07 - Pause A5 and preserve original seals

Investigate frozen domain shift on the separate branch. Candidate width calibration is an exploratory proposal only. Do not change conversion, point clouds or the scoring contract.

## 2026-12-07 - Close A7 and prepare frozen A6

Retain the negative width-calibration result without tuning the multiplier. Require explicit approval for frozen feature extraction and a separate source thinning diagnostic. No backbone or A5 training is authorized.

## 2026-12-07 - A6 training remains gated

Preserve all frozen and thinning receipts. Conditional feature shifts do not select a backbone objective. Further work needs a separately approved training design.
