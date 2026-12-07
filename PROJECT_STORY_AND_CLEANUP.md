# From DSERT-RoLL to CMHT: the experiment and what belongs in the paper

**Editorial review copy · 8 December 2026.** Sections 1–7 tell the research story. Section 8 proposes the IEEE narrative and figures. Section 9 identifies what a reproducible release needs. Use the section numbers to mark what you want to keep, shorten or cut.

**The paper in three sentences.** A released multimodal vehicle detector lost 15.25–46.44 Vehicle AP points when transferred from a sensor-matched DSERT-RoLL validation pilot to four CMHT drives. Most missed vehicles on the development windows had no sufficiently overlapping first-stage candidate, which motivated adapting the part of the detector that produces those candidates. Supervised fine-tuning of 10.12% of the existing parameters raised equal-drive mean AP from 59.13% to 65.60%, with gains on all three rainy night drives and a loss on the clear dusk drive. [Frozen comparisons](runs/frozen-target-ap-v4/summary.json) · [Development diagnosis](runs/recovery-diagnostics-v2/summary.json) · [Final four-drive results](runs/capacity-rotations-v3/capacity-rotations-summary.json)

## 1. Why we started

Cho et al. released a driving dataset and a 3D detector using LiDAR, radar and RGB, thermal and event imagery. CMHT offered a way to ask what happens on another vehicle platform with different sensors, annotations and scenes. We asked two questions. How much performance survives transfer with the original weights? Can labeled drives from the target platform help the detector on a drive excluded from training? The second question makes this **supervised cross-dataset adaptation**. [DSERT-RoLL paper](https://openaccess.thecvf.com/content/CVPR2026/html/Cho_DSERT-RoLL_Robust_Multi-Modal_Perception_for_Diverse_Driving_Conditions_with_Stereo_CVPR_2026_paper.html) · [CMHT data paper](https://doi.org/10.1016/j.dib.2025.111552) · [Original design decisions](DECISIONS.md)

The detector has two opportunities to succeed or fail. First, it turns range measurements into spatial features and a bird’s-eye-view map. A dense detection head uses these to propose candidate 3D boxes. Second, a region-of-interest (ROI) head gathers features around each candidate, including image features through camera fusion, then refines and scores the box. Refinement can improve a candidate it receives. A vehicle with no nearby candidate gives that stage little to work with. This distinction explains the sequence of experiments. [Released detector](https://github.com/Chohoonhee/DSERT-RoLL-3DOD/tree/158d3e1dce94ce804405ffbc2291351231431541/detection/al3d_det/models) · [Training implementation](scripts/train_cmht_fold.py)

## 2. Which data, sensors and metric we could compare

The **source pilot** was a subset of the authors’ validation split. We selected 16 contiguous frames from each of 22 sequences spanning six weather categories, giving 352 frames and 504 Vehicle labels in the scoring region. Reusing those frames let us change the active sensors while holding scene content and model weights fixed. The pilot is smaller than the published benchmark. [Pinned validation split](https://huggingface.co/datasets/jeongyh98/DSERT-RoLL/blob/a8e1162b1cc5c95e50ff2020d206af965758ddef/split/val.txt) · [Pilot selection and windows](runs/intake-feasibility-20261205/summary.json)

The **target cohort** contained every eligible labeled frame in four selected CMHT drives. Seventeen candidate frames lacked required thermal images. The resulting 8,996 frames contained 6,648 Vehicle labels in the scoring region. Car, Truck, Van, Bus and LongVehicle mapped to Vehicle. Grayscale thermal images were converted to the three-channel representation expected by the released encoder. We retained the center, dimensions and yaw of each eligible target box and preserved roll and pitch in the audit. [Drive membership](runs/cmht-target-raw-plan/summary.json) · [Thermal conversion](scripts/cmht_thermal.py) · [Tilt audit](runs/cmht-vehicle-tilt/summary.json)

CMHT had no usable event input for this detector. Dusk retained radar. The extracted night drives lacked verified radar-to-LiDAR timing, so we suppressed night radar even where radar files existed. The controls bypassed unavailable inputs while retaining fusion dimensions. These input-handling patches are part of the reproduction package. The later fixed-architecture claim concerns which weights and modules the adaptation itself used. [Suppression patches](patches/) · [Control checks](runs/local-suppression-verification-20261206-v1/)

| Frozen source control | Active inputs | Source Vehicle AP | Role |
|---|---|---:|---|
| S5 | LiDAR, radar, RGB, thermal, events | 86.92% | Original five-input reference |
| SE | LiDAR, radar, RGB, thermal | 87.22% | Source reference for dusk |
| SER | LiDAR, RGB, thermal | 83.39% | Source reference for the three night drives |

Suppressing radar after suppressing events cost 3.84 AP points on the pilot. We therefore compared rainy night drives with the 83.39% reference. Differences in sensor hardware, calibration, annotations, traffic and scene composition can still contribute to the gap. [S5 scores](runs/frozen-source-ap-v2/summary.json) · [Matched-control scores](runs/matched-source-ap-v5/summary.json)

**Metric.** Vehicle AP summarizes precision and recall across score thresholds. We used the pinned Waymo 3D evaluator at 0.50 intersection-over-union (IoU). Both predicted and labeled box centers had to lie within 70 m horizontal radius and ±35° forward azimuth. All eligible boxes were assigned to Level 1. Our viewing region, difficulty convention and cohorts differ from the source benchmark. We withdrew the proposed release-settings rescore. AP differences throughout this document are percentage points, calculated before rounding. [Scorer](scripts/waymo_vehicle_eval.py) · [Comparison with the paper’s evaluation](METRIC_AUDIT.md)

## 3. How the experiment became runnable

Kaggle producers read the source pilot and pinned 1.42 GB checkpoint from Hugging Face. For CMHT we inspected FRDR and the McMaster file share, selected the extracted archives by their contents, and used remote ZIP range reads. For example, the extracted night-rain-0 files are in `drive_night_rain_0_bag.zip`; the similarly named alternative contains a ROS database. The pilot plan covered 2.125 GB of raw source inputs. Six target shard ZIPs totaled 16.02 GB, with each producer budgeted separately under 8 GB. These figures measure raw input bytes and compressed output bytes respectively. Large artifacts for the reported runs were persisted privately on Kaggle. [Checkpoint digest](runs/checkpoint-verification/summary.json) · [CMHT release](https://doi.org/10.20383/103.01024) · [Shard receipts](runs/cmht-target-shards/summary.json)

The released detector needed a legacy Python/CUDA stack with compiled extensions. GPU queues and compiler/linker failures delayed the first inference. The successful route compiled for T4 on a Kaggle CPU, saved the environment privately, then restored it on a T4. A source frame and one sample from each target drive exercised the loader. A thermal channel mismatch surfaced during the target check. Separating detector execution from CPU scoring and saving predictions keyed by frame made later comparisons possible without repeating inference. Private notebook inputs sometimes needed owner attachment through the editor. Retain the working build, attachment map and save procedure for reproduction. The succession of failed runs can stay in history. [Successful build](https://www.kaggle.com/code/izhannasir/dsert-cmht-cpu-detector-build?scriptVersionId=378722365) · [Source forward](runs/source-forward-v2/summary.json) · [Target forward](runs/cmht-target-forward-v2/summary.json)

## 4. How much performance was lost, and how much came back

The first four numeric columns describe the original transfer experiment. The last two show the outcome after the experiments in sections 5–6. Each adapted drive score came from a separate model trained on the other three drives. The mean gives each drive equal weight.

| Held-out drive | Frames | Matched source AP | Frozen CMHT AP | Transfer loss (points) | Final CMHT AP | Recovery (points) |
|---|---:|---:|---:|---:|---:|---:|
| dusk_clear_0 | 3,377 | 87.22% | 66.44% | 20.78 | 64.28% | −2.16 |
| night_rain_0 | 3,108 | 83.39% | 36.94% | 46.44 | 56.36% | +19.41 |
| night_rain_1 | 1,864 | 83.39% | 68.14% | 15.25 | 72.53% | +4.39 |
| night_rain_2 | 647 | 83.39% | 65.01% | 18.37 | 69.23% | +4.21 |
| Equal-drive mean | 8,996 total | 84.35% | 59.13% | 25.21 | 65.60% | +6.46 |

The three 83.39% entries reuse one source control. Night-rain drive 0 contributed about 75% of the summed recovery. Excluding it leaves a mean gain of 2.15 points on the other drives. All four final scores remain below their matched source references. [Frozen drive scores](runs/frozen-target-ap-v4/summary.json) · [Final scores and counts](runs/capacity-rotations-v3/capacity-rotations-summary.json)

## 5. The early adaptations and the evidence that changed our direction

| Trial | What received updates | Where we evaluated it | Outcome vs. frozen |
|---|---|---|---|
| A3, refinement only | 73,728 existing weights in the ROI camera-attention value/output projections and second shared ROI convolution | night_rain_2 only | 60.85% AP, −4.17 points |
| A4, rank-four adaptation | 3,072 **added** parameters in six factor tensors at those same sites, with original matrices frozen | night_rain_2 only | 63.42% AP, −1.59 points |
| Heatmap only | 1,731 existing parameters in the final convolution that predicts likely object centers | Three development windows, then four drive-held-out fits | +0.09 points on development, +0.51 on night_rain_2, +0.21 across four drives |
| Heatmap plus geometry | 3,462 existing parameters in final heatmap, horizontal-center and height outputs | Three development windows only | +0.004 points on development, 0.086 points below heatmap alone |
| Broader first-stage tuning | 12,322,507 existing parameters in the feature extractor, bird’s-eye-view processing and proposal head | Same development windows, then four drive-held-out fits | +5.35 points on development, +6.46 across four drives |

**Refinement alone.** A3 and A4 both finished below frozen on the initial holdout. A4 changed the training architecture by adding factors, even though their initial effective update was zero. After these runs we required all future adaptation to use existing tensors. The original schedule of additional A3/A4 rotations was superseded. If the paper mentions A4, the architecture exception and the single-drive scope belong beside its result. [A3/A4 recipe](runs/local-bulk-acquisition-20261206-v1/adaptation-recipe.md) · [Scored fold](runs/adapted-night-rain-2/summary.json)

**Where the misses occurred.** We reserved the last fifth of eligible frames on each of three development drives for validation, separating training from validation by a 100-frame-ID buffer. Across those 1,671 validation frames, 200 of 209 missed Vehicle labels had no top-100 proposal reaching 0.50 3D IoU. All 150 misses in the night_rain_0 validation window were in that category. Three inspected misses contained 22, 22 and 32 LiDAR returns in their native boxes. The proposals with greatest overlap fell forward of one label and behind the other two. This evidence motivated training the proposal path. It leaves the physical timing and calibration explanation unresolved. [Split implementation](scripts/recovery_development.py) · [Diagnostic counts](runs/recovery-diagnostics-v2/summary.json) · [LiDAR inspection](runs/lidar-alignment-v2/alignment-audit.json)

**What the small proposal heads achieved.** Heatmap-only gave a small positive point estimate on night_rain_2. Its paired primary 95% interval was −0.11 to +1.29 points and included zero. Adding the center and height outputs did little on the matched development comparison and did not advance to a four-drive refit. Both interventions asked final output layers to work with frozen upstream features. [Heatmap holdout](runs/heatmap-night-rain-2-v2/adapted-target-ap.json) · [Heatmap interval](runs/heatmap-paired-interval-v2/paired-recovery-partial.json) · [Geometry development comparison](runs/geometry-development-ap-v3/geometry-development-ap.json)

## 6. The final fixed-architecture method

We selected complete existing blocks near a 10% trainable budget. The 118 tensors comprise the dense proposal head, the bird’s-eye-view fusion projection, two 2D backbone stages and their upsampling blocks, and the sparse 3D backbone’s conv3, conv4 and output convolution. These layers can change the features from which candidate locations, sizes, orientations and scores are predicted. The remainder of the 121,712,405-parameter detector stayed frozen. The inventory verified nonzero gradients on all 118 selected tensors across its probe. Broader tuning changed both the locations and the number of trainable weights, so the experiment cannot isolate parameter count as the reason it helped. [Module names, counts and gradient probe](runs/recovery-capacity-v3/capacity-inventory.json)

The recipe used supervised, drive-balanced sampling, FP32, AdamW at 0.0001, zero weight decay, seed 2026 and 256 optimizer updates with four accumulated frames per update. Equal-drive development AP reached 49.38%, beating frozen by 5.35 points and heatmap-only by 5.26. We locked the recipe, restarted each of four fits from the released weights, and scored each excluded drive on the same frames and labels as frozen. The three development drives informed recipe selection. Earlier results on night_rain_2 motivated the follow-up. A new external holdout would be needed to establish broader generalization. [Development scores](runs/recovery-capacity-fit-v2/development-ap.json) · [Four rotations](https://www.kaggle.com/code/izhannasir/cmht-recovery-capacity-rotations?scriptVersionId=379593015)

Two drives illustrate what the mean conceals. On **night_rain_0**, proposal coverage rose from 1,944 to 2,358 of 2,892 vehicles (67.22% → 81.54%), and unmatched detections with score ≥0.50 fell from 1,967 to 1,537. On **dusk_clear_0**, those unmatched detections also fell, from 393 to 253, yet proposal coverage fell from 1,296 to 1,264 of 1,694 vehicles and AP decreased. These are descriptive counts. AP itself uses the evaluator’s matching and full score sweep. [Paired counts by drive](runs/capacity-rotations-v3/capacity-rotations-summary.json)

## 7. Where the study stopped

The final training and point scoring are complete. At the 8 December editorial check, the capacity paired-interval CPU run was running and listed no output files. The earlier frozen-gap bootstrap also has no verified interval in the project record. The heatmap interval in section 5 belongs only to that trial. Report +6.46 as an observed mean gain. If the capacity output becomes available, check the primary interval, valid draws and block-width sensitivity before adding uncertainty language. That interval describes the four fitted models and evaluated drives. One seed, one budget, one dusk drive and differences between platforms limit what we can infer about new drives or the effect of rain itself. [Closeout](PROGRESS.md) · [Capacity interval job](https://www.kaggle.com/code/izhannasir/cmht-capacity-paired-interval)

## 8. What belongs in the two-column IEEE paper

| Recommendation | Material | Editorial reason |
|---|---|---|
| Keep in the main text | Question, sensor-matched source controls, common metric, four held-out folds, per-drive results | Together they establish what was lost, what recovered, and where the method hurt. |
| Keep in the main text | The 200/209 observation, the location of the final trainable blocks, and a heatmap-only comparison | These explain why this intervention was a reasonable choice and give it a smaller first-stage baseline. |
| Compress to one sentence or move to an appendix | A3/A4 on one drive and the geometry development trial | They are informative negative results with different evaluation populations. A single ranking of all methods would imply a comparison we never ran. |
| Keep in limitations | Development influence, one seed, four drives, platform differences, the dusk regression, confidence-interval status | These determine how broadly a reader can interpret the result. |
| Move to the reproduction guide or historical record | Archive names, runtime builds, GPU queues, private attachments and cell-by-cell repairs | Readers need the working route to repeat the work. The failed versions add little to the scientific argument. |

**Proposed figures, after you choose the narrative**

1. **One single-column architecture figure.** Draw range inputs → sparse 3D features → bird’s-eye-view features → proposal head → ROI refinement → scored boxes. Show the camera feature input at refinement. Shade the specific existing blocks tuned by the final recipe, using the module inventory in section 6. A legend can identify frozen components. This explains the intervention without reproducing the entire source architecture.
2. **One full-width results figure.** Give each drive a horizontal row on a common 0–100 AP axis. Mark its matched source reference with an open symbol and connect its frozen and adapted target scores with a line. Label the signed change. Readers can see the original gap, the outsized night_rain_0 gain and the dusk loss in one figure. Use the receipts linked in sections 2 and 4 and label the shared night source control. Keep exact values and frame counts in a compact table if space permits.
3. **Optional diagnostic inset.** Compare proposal coverage before/after on night_rain_0 and dusk with denominators, or use one audited development miss with LiDAR points, ground truth and the frozen proposal. A claim that the final model fixes that particular vehicle would require a paired rendering from its saved predictions. [Audited examples](runs/lidar-alignment-v2/)

Generate the plots from the score JSONs in one script. Export vector PDF for IEEE, verify labels at final column width and use distinct symbols for grayscale printing. Add uncertainty bars only to the comparison for which verified intervals exist. The current report and its figure predate the final result.

## 9. A smaller repository that a new reader can reproduce

At revision `c909223`, the committed tree contained **197 files totaling 3,755,898 bytes** (3.76 MB decimal, excluding Git history). The four largest directories were notebooks (42 files, 1.12 MB), runs (73 files, 1.09 MB), interface (24 files, 0.84 MB) and reports (7 files, 0.35 MB). All 39 scripts together occupied 0.17 MB. The largest obstacle to reproduction is choosing the correct entry point among overlapping experiments.

| Current material | Proposed treatment after editorial approval |
|---|---|
| Standalone interface prototype | First removal candidate from the paper release. Its preview, bundled D3 and assets produce none of the reported metrics. Removing this directory alone saves **839,988 bytes (22.4%)** in the checkout. Preserve a pre-cleanup tag for anyone using it. |
| Notebooks, scripts and patches | Expose one working path for acquisition, runtime build, source controls, frozen target, development selection, four final rotations and optional uncertainty. Retain both sensor-suppression patches. Archive failed GPU build attempts, wheel-budget probes and redundant single-fold launchers after checking dependencies. Keep the successful CPU build and a small metric fixture. |
| Run outputs | Keep source windows and revisions, target membership and exclusions, shard index, checkpoint hash, scoring contract, split hash, parameter inventory, score JSONs for all retained claims and verified intervals. Archive old build logs, repeated weight-coverage dumps and unused example PNGs. Keep A3/A4 and geometry receipts if their results appear even briefly. |
| Plans and progress documents | Put one short README and one reproduction guide on the release path. Distill sensor, label and metric decisions there. Archive superseded plans and historical logs at the pre-cleanup tag. Keep this review copy until editorial selection is done. |
| Reports and figures | Once approved, make one IEEE manuscript authoritative, with references, figure source and only the plotted assets it uses. Publish the compiled PDF with the release or keep one copy beside its source. Retire the intermediate manuscript and results illustration. |

### Files that look optional but currently have consumers

1. The rotations builder calls the recovery builder, which calls the target-forward builder. The latter reads the sample target-forward notebook as a template and extracts point-cloud functions from the CMHT audit script. The shard producer also reads the raw-plan notebook. Deleting files simply because they are named “sample” or “audit” would break these paths. [Rotations builder](scripts/build_recovery_capacity_rotations.py) · [Recovery builder](scripts/build_recovery_heatmap.py) · [Target builder](scripts/build_target_shard_forward.py) · [Shard builder](scripts/build_cmht_shard_notebook.py)
2. Generating notebooks reads result files too, including the capacity inventory, per-drive heatmap scores, raw target plan and matched source controls. The target builder embeds the S5 baseline as a literal. During cleanup, read it from the versioned S5 score and verify that the generated notebook produces the same comparisons. [Target builder](scripts/build_target_shard_forward.py) · [S5 score](runs/frozen-source-ap-v2/summary.json)
3. Kaggle notebooks embed helper code for offline execution. Retain the authoritative Python and a tested way to generate runnable notebooks. Where both copies remain, compare generated code cells against the distributed version. A private saved output is convenient for its owner. An independent reader needs upstream acquisition instructions, pinned versions, expected filenames and a route to equivalent outputs in their own account.

### Three paths through the release

| Reader’s goal | Minimum path | Checkpoint |
|---|---|---|
| Recreate paper tables and plots | Clone the small repo and run one receipt-to-figures script with the retained JSONs. This script is proposed work for the rewrite. | Reproduce section 4 and +6.4632 mean AP points from full-precision scores without Kaggle access. |
| Recompute the metric from saved detections | In Kaggle, attach the frozen and final prediction outputs and pinned evaluator environment. Pair by drive and frame ID, verify ground truth, then score. For the interval, also attach dusk shard 2 for timestamps. | 8,996 paired frames, 6,648 eligible labels and four drive scores. The small receipts alone can recreate the plots; rescoring requires the predictions. [Paired scorer](scripts/score_cmht_adapted.py) |
| Reproduce from upstream data | Inside Kaggle, acquire the pinned source pilot and checkpoint, build the runtime, stage six bounded target shards, run source controls and frozen target inference, reproduce the development split/selection if reported, then run the four locked rotations on T4. | Match input hashes and membership, 118 trainable tensors, per-fold counts and AP under a documented numerical tolerance. [Runtime builder](notebooks/dsert_cmht_cpu_detector_build.ipynb) · [Pilot producer](notebooks/dsert_cmht_source_pilot.ipynb) · [Rotations notebook](notebooks/cmht_recovery_capacity_rotations.ipynb) |

The original final GPU notebook uses **nine** private inputs: Private Checkpoint v1, CPU Detector Build v3, Frozen Target Predictions v4 and six CMHT shards v1 (dusk_clear_0 shards 1–2, night_rain_0 shards 1–2, night_rain_1 shard 1 and night_rain_2 shard 1). Keep a machine-readable manifest of upstream URLs, revisions, checksums, producer/consumer filenames, accelerator and internet settings. Acquisition runs inside Kaggle. Keep datasets, checkpoints, trained states and frame-level predictions there. The small public-facing package should be sufficient to regenerate figures and tell readers exactly what they must acquire to repeat computation. [Checkpoint identity](runs/checkpoint-verification/summary.json) · [Shard provenance](runs/cmht-target-shards/summary.json)

**Order of cleanup.** Select the claims and figures first. Preserve the existing manuscript edits and tag the pre-cleanup revision. Trace each retained claim from figure or table to score file, scorer, runnable notebook, inputs and source. Remove independent prototype material and obsolete experiments in a separate commit. From a fresh checkout, regenerate the notebooks, rebuild every table and plot, and walk through the private attachment instructions without relying on inherited mounts. A historical tag preserves prior work while the default checkout shrinks. Rewriting Git history would add risk for little benefit at this scale.
