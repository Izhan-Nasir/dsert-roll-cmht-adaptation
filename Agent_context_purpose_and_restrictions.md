# Project Context: Measuring Cross-Dataset Degradation of, and Then Adapting, a Frozen-Backbone Multi-Modal 3D Detector (DSERT-RoLL to CMHT)

**What this document is.** A briefing for an LLM agent that works as the **sole agent (planner and executor)** inside the human's **Antigravity IDE through the Codex extension**, with a **Kaggle MCP server** connected (see §3.5). All project work lives in the human's GitHub repository, **https://github.com/Izhan-Nasir/dsert-roll-cmht-adaptation.git** (see §3.4). It explains the **purpose** of the project, the **restrictions** we work under, and the **facts we know** about the model, the datasets and the platform. It deliberately contains **no experimentation plan, no work breakdown and no run list**. The agent is expected to design those itself and propose them to the human before building anything. Items marked **(verify)** are uncertain and must be checked by reading code or running small tests.

---

## 1. Purpose

### 1.1 Main purpose: a two-part study (degradation first, then adaptation)

The **main purpose** of this project is to answer two linked questions about the pretrained multi-modal autonomous-driving 3D object detector **DSERT-RoLL** (CVPR 2026, KAIST), which fuses LiDAR, 4D radar, RGB, thermal and event cameras, when it is moved to a different sensor suite, the **CMHT dataset**:

1. **Measure the degradation.** How much does the pretrained model's 3D detection performance **drop when it is tested on the new dataset (CMHT) with no adaptation**? This is a measurement of the domain/sensor-suite gap itself, and it is the **first and primary deliverable**.
2. **Then adapt and measure the recovery.** After the degradation has been measured, apply **parameter-efficient adaptation** to the new dataset and measure **how much of that degradation is recovered**, and by which kind of adaptation.

The order matters and is part of the design: **test on the new dataset first (zero-shot), quantify the degradation, and only then adapt to improve it.** Adaptation is evaluated *against* the measured degradation, so without part 1 the adaptation results have no meaning.

> Central question: When a pretrained five-modality detector is applied to a new sensor suite that lacks one of its modalities (event), **how much does its performance degrade, and how much of that degradation can light-weight adaptation (A3, A4) recover?**

### 1.2 What "degradation" means here (requirements, not a run plan)

- Degradation is the **drop in detection performance of the same frozen model, evaluated with the same metric and evaluator settings, between the source domain (DSERT-RoLL) and the target domain (CMHT)**. It is reported with uncertainty (§3.1).
- The DSERT-RoLL side of the comparison comes from **our own runs on the small DSERT-RoLL pilot subset** (§3.2), not from the paper's tables.
- The CMHT zero-shot model necessarily runs with the event branch suppressed (§2). The measured drop therefore mixes **two causes**: (a) the sensor/domain shift (different LiDAR, radar, thermal optics, RGB camera, calibration, scene types) and (b) the removal of the event modality. The agent must design the measurements so these two causes are **not silently conflated** (for example by also measuring the frozen model on DSERT-RoLL with the event branch suppressed, so the effect of suppression alone is visible). The agent proposes the exact design and the human approves it.
- Source and target numbers must be **comparable**: same class (Vehicle primary), same range limit, same IoU threshold, same evaluator and difficulty setting, with differences in class set (CMHT has no bike) and point-count-based filtering handled and documented (§5).
- Degradation is reported **per CMHT drive, descriptively**, because weather and lighting are confounded in CMHT (§3.1).

### 1.3 Adaptation (the second half of the study)

Adaptation is the **core requirement of part 2**. The chosen approaches are:

| Approach | Meaning |
|---|---|
| **A3, partial fine-tuning** | Freeze most of the network (for example the camera and range-sensor backbones) and train only selected parts such as the fusion layers, detection heads and ROI refinement. |
| **A4, adapters / low-rank updates** | Insert small trainable modules (for example adapters or low-rank updates) into the backbones or fusion layers while the original weights stay frozen. |

Not selected: full fine-tuning of the whole network, input-statistics re-estimation as a standalone method, pseudo-label self-training, and learning a substitute for the event branch. They may be mentioned as future work but are **not part of this project** unless the human says otherwise.

**Recovery** is defined relative to the measured degradation: how much of the zero-shot drop on CMHT is closed by each adaptation approach, evaluated on **held-out drives** (§3.1), with uncertainty.

The **zero-shot evaluation** (the pretrained model applied to CMHT with no adaptation, event suppressed) is therefore not an optional baseline: it is **the degradation measurement itself and the reference point for every adaptation result.**

---

## 2. The event-camera problem (why this is not a trivial transfer)

The released checkpoint was trained with five inputs (LiDAR, 4D radar, RGB, thermal, event). CMHT has no event data. Therefore:

- The event contribution must be **suppressed inside the network** (the pretrained fusion layers expect three camera slots), without needing event data to exist.
- During adaptation the event branch stays suppressed, so the adapted model learns to work without it. This is intended.
- Suppressing event is likely out-of-distribution for the pretrained network (no modality-dropout setting appears in the config **(verify in training code)**). The zero-shot reference (and therefore the degradation measurement in §1) is "frozen model with the event branch suppressed", **never** a model that should be described as a four-modality model.
- The paper's own event ablation compares separately trained networks. It is **not** a substitute for our measurements and must not be used as one.

**Design intent for suppression:** remove the event camera's contribution at the **per-voxel feature after cross-attention and before the gate/concatenation**, at every call site where event-derived features are consumed (fusion may run at several scales **(verify)**). Zeroing the raw event input or the 2D encoder output does **not** give zero contribution, because attention and normalisation layers can still emit non-zero values via biases. The event backbone and cross-attention should be **bypassed**, not computed and discarded, so the same code path works when no event files exist. Defaults must remain a strict no-op for the unmodified model.

---

## 3. Restrictions

### 3.1 Scientific restrictions

| Restriction | Detail |
|---|---|
| Order of study | **Degradation (zero-shot on CMHT) is measured before and independently of adaptation**; adaptation results are always reported relative to it (§1). |
| Adaptation scope | Only **A3 and A4** (§1.3). No full fine-tuning. |
| Event handling | Event is suppressed identically wherever the model is used on CMHT, and during adaptation. |
| **Split by drive, never by frame** | CMHT has only **four drives**; neighbouring frames are near-duplicates, so a frame-level split would leak. Adaptation and test data must come from different drives. With four drives, leave-one-drive-out is the principled scheme if compute allows; the agent proposes the exact protocol. |
| No weather or lighting claims on CMHT | CMHT's drives confound them (clear exists only at dusk, rain only at night; see §5). CMHT results are reported **per drive**, descriptively. Weather breakdowns are allowed only on DSERT-RoLL, as descriptive numbers from a small subset. |
| Zero-shot and adapted results are separate claims | Never merged into one headline number. Degradation and recovery are reported as separate, clearly labelled quantities, each with uncertainty. |
| Degradation attribution | Do not attribute the whole source-to-target drop to sensor shift; the event suppression contributes and must be separated or explicitly flagged (§1.2). |
| No reproduction of the paper | We do **not** try to match published numbers and do not use paper tables as baselines. Our own runs are the baselines. |
| No contact with the authors | Anything unknown is resolved by reading code and running small tests. |
| Precision | FP32 for reported results. Mixed precision only as a documented fallback applied consistently, if memory forces it. |
| Statistics | Report uncertainty. Resample by sequence/drive or contiguous time blocks, never by individual frames. Differences smaller than their interval are not effects. |
| Claims | Claim only a measured degradation and measured recovery on this checkpoint and these datasets. State the limits: small DSERT-RoLL subset, one pretrained checkpoint, one small target dataset with different sensors, a fixed set of CMHT drives. Do not claim robustness to weather on CMHT, event-camera robustness on CMHT, or generality to other datasets. |

### 3.2 Data restrictions (the human's disk space)

- **Collaborator update, 2026-12-05.** Acquire every dataset, checkpoint and large file directly from its original host inside a private internet-enabled Kaggle notebook launched through MCP. Apply the source pilot budget on Kaggle. Use private Kaggle outputs or private datasets for reuse. Keep the checkpoint private to the owner's controlled compute under the original non-redistribution rule.
- The local workspace contains code, configurations, small metadata, logs, metrics and selected small figures only. Local downloads of datasets, checkpoints or large files require a future explicit exception from the collaborator. Inspect data, make overlays and convert CMHT inside Kaggle. Ask before any manual step and never assume local staging capacity.
- Any downloader must be capped by a disk budget (suggested default about 8 GB), take sequences only from the dataset's **validation split** list, cover the six weather folders if the budget allows, and fetch only what the model reads (left RGB, left thermal, left events, Livox LiDAR, radar, labels). Right cameras, right events and the short-range Ouster LiDAR are not used by the checkpoint **(verify)**.
- The real Hugging Face folder layout of the dataset is not verified; any downloader must discover the layout before assuming names and offer a dry run that prints the plan and total size.
- CMHT: use the **original frame-by-frame extracted release**, not the Voxel51 repackaging, and not the raw ROS2 bags. Check sizes before downloading.
- Because CMHT labelled data is scarce (about 9,000 frames, four drives), adaptation must be designed to avoid overfitting and to leave meaningful held-out data.

### 3.3 Platform restrictions (Kaggle)

The agent authors code locally and uses the Kaggle MCP server (§3.5) to push notebooks, run them, poll status and retrieve small summaries. If a capability or source is unavailable from Kaggle, report the exact operation, files and sizes, options and a recommendation. Ask before any UI or source-access assistance. The following platform facts are recalled from memory and must be verified and recorded by the agent early:

- Small working directory (about 20 GB), session length up to about 12 hours, a weekly GPU quota, GPU of type P100 or T4 (compute capability 6.0 / 7.5), limited RAM, internet that must be enabled in the notebook and may require phone verification.
- **No Docker.** The upstream code needs an old stack: **Python 3.6, PyTorch 1.10.0+cu111, `spconv-cu111`, `mmcv-full==1.4.0`, `timm<0.6`, the TF-2.0 Waymo API and custom CUDA ops** (including a deformable-attention op) built by `setup_py.sh`. This must be built inside a notebook (for example a Miniconda environment with a CUDA 11.1 compiler) and the compiled environment should be packed and saved as a Kaggle dataset so later sessions restore it. **Build success on Kaggle is untested and is the largest technical risk.** If it cannot be made to work, report the exact failing step and let the human decide (for example a rented GPU VM with Docker). Do not silently change the study.
- Sparse-convolution wheels may not support the assigned GPU architecture; check early on the GPU.
- **Training memory is an open question.** The authors trained with batch size 8 per GPU on 48 GB cards. A 16 GB Kaggle GPU may require a very small batch, gradient accumulation or freezing more of the network. A3 and A4 reduce this need because most weights stay frozen, but this is **unverified** and the agent must measure it.
- Sessions die. Training and evaluation must be checkpointable and resumable, with progress written to disk. Notebooks should be thin launchers; logic belongs in scripts shipped as a small code dataset. Because runs are started and monitored through the MCP server, design runs so they can be **polled and resumed without human involvement**.
- Event voxel grids are about 16 MB per frame uncompressed (shape 5×704×1152, float32); they are large, so only create what is needed and delete what is not.
- **No GPU exists locally.** Run CUDA work and all work on data or weights, including CPU downloads, inspection, conversion and large-output analysis, on Kaggle. Local CPU work is limited to code and small artifacts.

### 3.4 Engineering restrictions

- **Project repository (ours):** `https://github.com/Izhan-Nasir/dsert-roll-cmht-adaptation.git`. This is where all of our work lives: the patches or overlay on upstream, event-suppression code, CMHT converter, adapter/partial-finetuning code, configs, scripts, notebook launchers, run records, analysis code, result tables and figures, and the notes files (`TOOL_INVENTORY.md`, `PROGRESS.md`, `DECISIONS.md`). Use it as the single home of the project and the basis of the paper's reproducibility.
  - It is **separate from the upstream code repository** (`Chohoonhee/DSERT-RoLL-3DOD`, §4), which stays untouched at a pinned commit. Reference upstream by pinned commit (for example a git submodule or a documented clone-and-patch step), do not copy it wholesale into our repo.
  - **Never commit** the checkpoint, any DSERT-RoLL or CMHT data, event voxel grids, large outputs, credentials or tokens. Add a `.gitignore` for these in the first commit. Large results go to Kaggle outputs or are summarised into small files (metrics JSON/CSV, figures).
  - Treat the repository as potentially public: nothing in it may be something we are not allowed to redistribute (checkpoint, restricted data) or a secret.
  - Commit small and often with clear messages. Push at the end of each milestone, and report what was pushed. Never force-push or rewrite history without asking the human. Whether the repository is currently public or private is unknown **(verify)** and does not change the rules above.
- Keep the upstream repository untouched at a pinned commit; deliver changes as patches or an overlay.
- Read the upstream code before designing patches or converters; do not guess module names, tensor shapes, config keys or file formats.
- Everything added must be opt-in; defaults reproduce the unmodified model exactly.
- Make every run reproducible: record upstream commit, config, checkpoint SHA-256, dataset revision, seed, GPU and software versions.
- The checkpoint is a PyTorch pickle with no stated licence; load it only in the controlled environment, record its hash, and do not redistribute it.

### 3.5 Agent runtime environment (Antigravity + Codex extension + Kaggle MCP)

**Setup.** The agent runs in the Codex extension inside Antigravity, with access to the local workspace and terminal and to a **Kaggle MCP server**. Several different Kaggle MCP servers exist (the official remote server and community ones) with different tool sets, so **which server is connected and what it can do is unknown until checked** **(verify)**.

**First action: inventory the tools.** Before proposing a plan, list every available MCP tool and record it in a short `TOOL_INVENTORY.md` in the workspace. Mark for each need below whether it is **supported, partly supported, or not supported**, based on the tool list and, where cheap, a harmless test (never a guess):

| Need | Question to settle |
|---|---|
| Push and update a notebook or script | Can it be pushed as a private kernel, and can it be updated in place? |
| Attach datasets and a code dataset to a kernel | Can dataset sources be set from the tool, or only in the Kaggle UI? |
| Create or version a **private** dataset and upload files | Is dataset creation or upload available, and what file-size limits apply? (Some servers lack it.) |
| Start a run, poll status, read logs | Is there a status call with a failure message, and a way to read stdout/stderr? |
| Retrieve output files | Can outputs be downloaded to the local workspace? |
| Select GPU, enable internet, set persistence | Can accelerator type, internet and session settings be set from the tool? Some servers let Kaggle assign the GPU automatically; if so, record the GPU from inside the run. |
| Cancel a run | Is there a cancel call, so a bad run does not burn quota? |
| Check quota | Is remaining GPU quota visible anywhere? |

**Execution model.** Kaggle runs are **batch**, not interactive: push, wait for startup (can take a minute or two), run, read output. The agent cannot attach a debugger or poke at a live session. Therefore:

- Prefer **small, falsifiable smoke tests** (import check, op compilation, one forward pass, one batch, one evaluation of a handful of frames) before any long run.
- Every failed iteration costs startup time and possibly weekly GPU quota, so batch related checks into one run and log everything needed to diagnose a failure from the output alone.
- Run data acquisition, inspection, preprocessing, conversion and CUDA work inside Kaggle. Author patches and run data-free CPU tests locally. Transfer back small summaries and selected small inspection figures only.

**Approval gates (the human must say yes first).**

- Any run that consumes **GPU quota** beyond a short smoke test, and any run expected to take more than a few minutes.
- Persist approved study inputs as owner-private Kaggle dataset versions or notebook outputs. Fetch the checkpoint directly from its pinned source on Kaggle and preserve §3.4 non-redistribution. The collaborator authorized a short, private CPU feasibility check before study approval.
- Any deletion of persisted datasets, models, kernels, local data or completed results, and any overwrite of a previous result. The collaborator authorizes automatic cleanup of disposable Kaggle intermediates created by the run after their last verified use, including regenerable event grids.
- Any change to the study design or to a restriction in this document (§8).
- Any history rewrite, force-push, or change of the repository's visibility or settings.

**Secrets and hygiene.**

- The Kaggle token and any other credential is **never written** into notebooks, scripts, logs, patches, commits or outputs. Use the MCP server's own configuration or environment variables.
- Do not paste secrets into notebook cells or datasets that will be uploaded.

**Persistence across the agent's own sessions.** The agent's context is finite and long projects span many sessions. Keep the state on disk in the workspace so any session can resume from files alone: a `PROGRESS.md` (what is done, what is running, what is next), a `DECISIONS.md` (choices made and why, including approved deviations), the `TOOL_INVENTORY.md`, and the run records required by §3.4. Update them after every meaningful step, and commit them to the project repository (§3.4). This document remains the source of truth for purpose and restrictions; if the agent's notes ever contradict it, this document wins.

---

## 4. What we know about the model and code

**Resources**

| Item | Location |
|---|---|
| Code | `https://github.com/Chohoonhee/DSERT-RoLL-3DOD` (built on LoGoNet) |
| Checkpoint | `https://huggingface.co/HoonheeCho/DSERT-RoLL-3DOD`: one file `checkpoint_epoch_20.pth` (1.42 GB), no model card, no stated licence. It is the only released checkpoint. |
| Paper | arXiv 2604.03685 (CVPR 2026); project page `https://jeongyh98.github.io/dsert-roll/` |
| Dataset | `https://huggingface.co/datasets/jeongyh98/DSERT-RoLL` (CC-BY-4.0, about 286 GB, 196 sequences: 136 train, 60 validation). A changelog entry from 2026-05-28 says `Normal` and `Night` weather categories were merged into `Clear`. |

**Architecture** (from the paper description and the README/`ours.yaml`; the fusion source code itself has **not** been read)

- Two-stage detector. Stage 1: LiDAR and 4D-radar voxel features are fused in bird's-eye view; a CenterPoint-style head (classes Vehicle, Pedestrian, Bike) produces initial boxes. Stage 2 (`LoGoHead`) refines boxes using fused voxel features. **Cameras influence only refinement and scoring, not the initial proposals.** This matters for adaptation: if CMHT's problem is range-sensor geometry, tuning camera and fusion layers cannot fix it.
- Three camera inputs, each with its own Swin-T + FPN backbone reduced to 64 channels at stride 4: RGB, thermal, event. Only the **left** camera of each stereo pair is used. Event input is a 5-bin voxel grid (5, 704, 1152) produced by a preprocessing script; the README warns not to change its defaults.
- Only the **long-range Livox LiDAR** is used. 4D radar points carry Doppler.
- Camera–LiDAR fusion: each non-empty voxel is projected into each image, features are sampled, **deformable cross-attention** (voxel feature as query) gives a per-camera voxel feature, the three are concatenated, a **per-camera gate** reweights them (according to the paper, one scalar per camera per frame), and the result is concatenated with the original voxel features and passed through an FFN. Config shows `FUSE_MODE: crossattention_deform`, cameras `camera_0/1/2` with image scales 0.25 / 1.0 / 0.5, and 64-channel features. **The mapping of `camera_0/1/2` to RGB/thermal/event is unverified.**
- Evaluation uses the official Waymo `compute_ap`, with the front range limited (paper: X within [0, 70] m), 3D IoU 0.5, main results on the Vehicle class. The difficulty level printed by the repo is unverified.
- Post-processing: score threshold 0.1, NMS 0.7, centre range [0, −80, −10] to [80, 80, 10].
- Training in the repo: two-stage ("load first-stage checkpoint" comment in the config), 20 epochs, Adam with one-cycle schedule, learning rate 1e-3. How the released epoch-20 checkpoint maps onto these stages and what state it contains (model only, or optimiser too) is **unverified**.

**DSERT-RoLL layout in the repo's convention**

```
dsert_roll/
  ImageSets/final/{train,val}.txt
  processed_data/<Weather>/<sequence>/
    label.pkl                      # meta (calibration, weather, light) + per-frame info and 3D annos
    LIDAR_LIVOX_Tilted/*.npy       # used
    LIDAR_OUSTER_Tilted_90_degree/ # not used
    RADAR_Tilted/*.npy             # used
    rectified_crop_RGB_{L,R}/*.jpg # left used
    rectified_THERMAL_{L,R}/*.png  # left used
    rectified_EVENT_{L,R}/*.npz    # raw events; left used after voxelisation into VOXEL_L/
```
Weather folders: `Clear, Fog, Light_Rain, Heavy_Rain, Light_Snow, Heavy_Snow`. The "Tilted" folder names suggest tilted mounting or tilt-corrected data; the coordinate convention must be understood from code and calibration **(verify)**.

---

## 5. What we know about CMHT

**Source.** McMaster University, Hamilton, Ontario. Paper: Zhang et al., *Data in Brief* 60 (2025) 111552, DOI 10.1016/j.dib.2025.111552. Data: FRDR, DOI `10.20383/103.01024` (licence CC0 1.0 per the record quoted by Voxel51). The Voxel51 dataset card also lists a file share `https://macdrive.mcmaster.ca/d/2d54f23bc41f48bd9a2d/` **(verify contents)**. The Voxel51 / Hugging Face MCAP version is a visualisation repackaging (rewritten timestamps, sparse embedded labels) and should not be used for evaluation or training.

**Content.** About 9,000 labelled frames in **four drives**: `dusk_clear_0`, `night_rain_0`, `night_rain_1`, `night_rain_2`. Clear exists only as dusk, rain only at night, so **weather and lighting are perfectly confounded**; there is no fog, snow, HDR or overexposure. The original MacDrive archive for `night_rain_2` contains 671 radar PCD files (Kaggle directory probe, 2026-12-05). Verify usable returns, matching frames, timing and calibration before deciding how to treat radar on this drive. The proposed missing-radar control is on hold pending collaborator approval.

**Sensors versus DSERT-RoLL** (spec values as reported; verify against the files)

| Sensor | DSERT-RoLL (as used by the checkpoint) | CMHT |
|---|---|---|
| LiDAR | Livox HAP, 150 m, about 120°×25° field of view, dense non-repetitive scan | Velodyne HDL-32E, 32 channels, 360°, about 41° vertical, sparse ring pattern |
| 4D radar | Retina-4FN, about 100°×24° | Retina-4fn, about 30°±15° horizontal, 24°±12° vertical; translation-only radar-to-LiDAR extrinsic |
| Thermal | FLIR A65, 640×512, about 90°×69° | FLIR A65, 640×512, about **25°×20°** (much narrower lens) |
| RGB | 2448×2048 machine-vision camera, about 82°×66° | Logitech Brio webcam, about 90° diagonal |
| Event | Prophesee EVK4 | none |
| Synchronisation | hardware-synchronised suite | only the LiDAR triggers the cameras (about 10 Hz); radar and GPS/IMU are approximately aligned; in the three night-rain drives radar is **not** synchronised with LiDAR and cameras |

The same radar and thermal product names do **not** mean the same behaviour; treat them as a mismatch.

**Annotations.** Manual 3D boxes in SUSTechPOINTS on LiDAR frames; classes `Car, Truck, Van, Pedestrian, Bus, LongVehicle` (no bike). Every LiDAR-detected object is labelled. Pedestrians are few. Calibration is per-drive JSON (checkerboard for camera–LiDAR, heated checkerboard for thermal, translation-only radar–LiDAR); no `/tf` tree.

**Implications**

- Class mapping: `Car/Truck/Van/Bus/LongVehicle → Vehicle`, `Pedestrian → Pedestrian`; Vehicle is the primary class.
- **Coordinate frame and ground height** are a classic cause of catastrophic cross-dataset failure. Inspect ground height and pitch in both datasets and express CMHT in DSERT-RoLL's convention. This is data conversion hygiene, not one of the adaptation methods, and must be documented.
- Radar Doppler convention and timestamp offsets need inspection.
- LiDAR differences change points-per-object, which can affect any point-count-based difficulty filtering in the evaluator.
- Projection overlays (LiDAR into RGB and thermal; BEV plot of points plus GT boxes) are the first sanity check; if they look wrong, the calibration convention is wrong and nothing downstream is meaningful.
- Recommended (not mandated): convert CMHT into the **DSERT-RoLL folder and `label.pkl` format** so the repo's dataset class, training and evaluation code are reused with minimal changes.

---

## 6. Open questions the agent must resolve itself

1. Which of `camera_0/1/2` is the event camera.
2. Every call site of the fusion module and whether it runs at several scales.
3. Gate implementation (independent sigmoid per camera, or softmax across cameras).
4. How the loader indexes frames from `label.pkl` and whether frame subsampling is safe.
5. Which config key controls reading event files, and what breaks if events are absent.
6. Exact coordinate, box and calibration conventions of the DSERT-RoLL format.
7. What the released checkpoint contains and how it maps to the two training stages; which parameters exist in the backbones, fusion layers, heads and ROI head (needed to choose what A3 freezes and where A4 adapters go).
8. Whether training is possible on a 16 GB Kaggle GPU and at what batch size.
9. Which Waymo difficulty level the evaluator prints.
10. The real Hugging Face folder layout of DSERT-RoLL, and the exact contents of the CMHT extracted release.
11. Which Kaggle limits and GPU type actually apply, and the working Python 3.6 build recipe.
12. How to make source (DSERT-RoLL) and target (CMHT) metrics strictly comparable for the degradation measurement (class mapping, range limit, difficulty level, point-count filtering), and how to separate the effect of event suppression from the sensor-shift effect.
13. Which Kaggle MCP server is connected, which of its tools work, and which of the needs in §3.5 (dataset upload, accelerator and internet settings, log retrieval, cancel, quota visibility) it does **not** cover and therefore fall back to the human.

---

## 7. Known risks

| Risk | Note |
|---|---|
| Python 3.6 / CUDA 11.1 build on Kaggle fails or mismatches the GPU | Highest technical risk |
| Training does not fit in memory or time on Kaggle | Unmeasured; A3/A4 reduce but do not remove the risk |
| Kaggle MCP server lacks a needed capability (dataset upload, GPU or internet settings, logs) | Inventory early (§3.5); route the gap to the human instead of improvising |
| Burning GPU quota on avoidable failed runs | Smoke tests first, batched checks, approval gate for long runs (§3.5) |
| Credential leakage or accidental public upload | Never write tokens to files; private datasets only; approval gate (§3.5) |
| Agent loses state between sessions | Keep `PROGRESS.md`, `DECISIONS.md`, `TOOL_INVENTORY.md` current (§3.5) |
| Overfitting on four drives | Drive-level splits; parameter-efficient methods; report uncertainty |
| Event suppression is out-of-distribution | Describe the baseline honestly (§2); it inflates the measured degradation, so separate it from sensor shift (§1.2) |
| Degradation number is not comparable across datasets | Different class sets, LiDAR density and filters; harmonise and document the evaluation (§1.2, §5) |
| CMHT conversion errors (frames, calibration, box conventions) | Verify with overlays and checks independent of CMHT |
| Range-sensor mismatch limits what camera/fusion adaptation can recover | Stage 1 proposals come only from LiDAR and radar |
| Radar timing and Doppler issues in night-rain drives | Inspect original radar records, frame correspondence and extrinsics on every drive. Consult the collaborator before using a missing-radar control. |
| Version drift (dataset relabelled on 2026-05-28; checkpoint uploaded around then) | Pin dataset revision, checkpoint hash, upstream commit |
| Undefined licence for code and checkpoint | Cite properly; do not redistribute the checkpoint |

---

## 8. How to work

- **First inventory, then propose.** Your first step is the tool inventory in §3.5 (it is read-only and needs no approval). Then, before writing project code, send the human a short proposal: your work breakdown, repository and notebook layout, and the assumptions you will verify first. The proposal must show how you will **measure the zero-shot degradation on CMHT first** and then measure recovery under A3 and A4. Wait for approval.
- Work in the project repository (§3.4): first commit is the layout plus `.gitignore`; push at milestone ends.
- Follow the approval gates in §3.5 for quota use, uploads, deletions and any design change.
- Read the upstream code before designing anything that touches it.
- Prefer small, falsifiable checks over large unverified builds; test on Kaggle early and in small steps.
- Report blockers with the exact failing command and output. Do not work around a blocker by changing the study design or the restrictions above.
- Keep every claim consistent with §3.1 in all tables, captions and summaries.
- Every results table or summary must show the **degradation** (source vs target zero-shot) and the **recovery** (adapted vs zero-shot on held-out drives) as distinct, labelled quantities.
