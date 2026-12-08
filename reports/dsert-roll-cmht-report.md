# Cross-dataset Vehicle 3D detection from DSERT-RoLL to CMHT

**Results available as of 7 December 2026**

## Abstract

We measured how a released DSERT-RoLL multimodal 3D detector transfers to CMHT and whether updating a small part of the detector recovers Vehicle average precision (AP). We scored 352 frames from 22 DSERT-RoLL validation sequences and 8,996 eligible frames from four CMHT drives. The frozen detector lost 15.25–46.44 AP points across target drives relative to source evaluations with the same active sensor types. On the completed held-out drive, `night_rain_2`, partial fine-tuning (A3) scored 60.85% AP and rank-four adaptation (A4) scored 63.42%, compared with 65.01% before adaptation. A4 lost less AP than A3 on this fold. Both adaptation methods finished below the frozen baseline. The other six fits and bootstrap confidence intervals remain pending.

In the subsequent proposal-head experiment, we updated 1,731 parameters and scored 1,671 reserved validation frames from the three development drives. Vehicle AP changed from 84.38% to 84.22% on dusk_clear_0, from 0.00% to 0.00% on night_rain_0, and from 47.70% to 48.13% on night_rain_1. Equal-drive mean AP increased by 0.09 points, meeting the prespecified selection rule. Across the three windows, high-confidence unmatched detections fell from 364 to 294, while top-100 proposal hits fell from 410 to 407 of 627 labels. After refitting the locked recipe, held-out AP reached 65.53%, gaining 0.51 points over frozen. [Development scores](../runs/recovery-heatmap-v3/development-ap.json)

## 1. Research questions

1. How much Vehicle 3D AP does the pretrained detector lose when transferred from DSERT-RoLL to CMHT, after accounting for which sensors the model can use?
2. How much AP can partial fine-tuning and rank-four adaptation recover on a CMHT drive excluded from training?

Cho et al. introduced DSERT-RoLL as a multimodal driving benchmark with stereo event, RGB and thermal cameras, radar and LiDAR. Zhang et al. released CMHT recordings with LiDAR, radar, RGB and infrared imagery across several driving conditions. We use a released DSERT-RoLL detector and evaluate it on both datasets under a common Vehicle scoring rule. [DSERT-RoLL paper, CVPR 2026](https://openaccess.thecvf.com/content/CVPR2026/html/Cho_DSERT-RoLL_Robust_Multi-Modal_Perception_for_Diverse_Driving_Conditions_with_Stereo_CVPR_2026_paper.html) · [CMHT paper, Data in Brief 2025](https://doi.org/10.1016/j.dib.2025.111552) · [CMHT dataset](https://doi.org/10.20383/103.01024)

## 2. Data and evaluation

The source pilot used 16 contiguous frames per validation sequence across six weather categories. The target cohort comprised one clear dusk drive and three rainy night drives. We excluded 17 candidate frames with missing thermal images and used the same eligible target IDs for frozen and adapted evaluation. CMHT grayscale thermal images were replicated across three channels after normalization and resizing to match the pretrained encoder's input. [Source manifest](../runs/intake-feasibility-20261205/summary.json) · [CMHT plan](../runs/cmht-target-raw-plan/summary.json) · [Thermal adapter](../scripts/cmht_thermal.py)

The source reference S5 uses LiDAR, radar, RGB, thermal and events. SE suppresses events. SER suppresses events and radar. CMHT has no event stream suitable for this detector. The dusk evaluation retains radar and uses SE as its source reference. The three night evaluations suppress radar because the extracted night data lack verified LiDAR-aligned radar timing, and use SER as their source reference. These controls align active sensor types across datasets. Hardware, calibration, scene composition and annotation differences still contribute to the comparison. [Sensor decisions and CMHT audit](../DECISIONS.md)

We report Vehicle 3D AP from the pinned Waymo Level-1 evaluator at 0.50 3D IoU. Predictions and ground truth use the same LiDAR-frame mask of at most 70 m horizontal range and ±35° forward azimuth. CMHT Car, Truck, Van, Bus and LongVehicle annotations map to Vehicle. Scoring uses the original center, dimensions and yaw of each eligible Vehicle box, with roll and pitch retained in the annotation audit. Proposal recall measures the fraction of eligible Vehicle labels covered at 0.50 3D IoU by up to 100 class-agnostic proposals per frame. [Scoring contract](../DECISIONS.md) · [Evaluator wrapper](../scripts/waymo_vehicle_eval.py)

## 3. Adaptation protocol

Each fold starts from the released checkpoint, trains on three drives and evaluates on the fourth. Both methods update the same value and output projections in ROI camera fusion and the second shared convolution in the ROI head. A3 trains the full weights of those layers (73,728 parameters). A4 freezes their pretrained weights and learns rank-four additive updates (3,072 parameters), with an exactly zero update at initialization. The matched schedule uses 256 optimizer updates, four accumulated batch-one samples per update, AdamW at a learning rate of 0.0001, zero weight decay and seed 2026. The two completed runs held out all 647 eligible frames of `night_rain_2`. [Adaptation protocol](../DECISIONS.md) · [Training implementation](../scripts/train_cmht_fold.py)

A4 checked exact equality of the effective pretrained weights at initialization. Repeated frozen GPU inference showed small floating-point variation. The amended prediction check required one-to-one detections with the same classes and fixed tolerances of 0.001 per box component and 0.0001 per score. The recorded largest nearest-detection component differences were about 0.0000019 across repeated frozen passes and 0.0000038 with adapters installed. Both comparisons passed. [Saved A4 parity receipt](../runs/adapted-night-rain-2/summary.json)

## 4. Results

![Bar charts showing frozen AP loss on each target drive and frozen, A3 and A4 AP on held-out Night rain 2](dsert-roll-cmht-results.png)

*Figure 1. The left panel reports AP lost relative to the sensor-matched source. The right panel reports absolute AP for the three models on the completed holdout. Both panels show point estimates.*

### Frozen source controls

All three source controls used the same 352 frames and 504 eligible Vehicle labels.

| Source configuration | Vehicle 3D AP | Change from S5 |
|---|---:|---:|
| S5, five active inputs | 86.92% | 0.00 points |
| SE, events off | 87.22% | +0.31 points |
| SER, events and radar off | 83.39% | −3.53 points |

With events already off, suppressing radar reduced source AP by 3.84 points. The small SE increase is a pilot point estimate. [S5 result](../runs/frozen-source-ap-v2/summary.json) · [SE and SER results](../runs/matched-source-ap-v5/summary.json)

### Frozen transfer to the four CMHT drives

Positive AP drops indicate lower target performance. AP differences use full precision before rounding.

| Target drive | Frames | Vehicle labels | Frozen AP | Drop vs. S5 | Drop vs. matched source | Proposal recall |
|---|---:|---:|---:|---:|---:|---:|
| `dusk_clear_0` | 3,377 | 1,694 | 66.44% | 20.48 | 20.78 (SE) | 76.51% |
| `night_rain_0` | 3,108 | 2,892 | 36.94% | 49.97 | 46.44 (SER) | 67.22% |
| `night_rain_1` | 1,864 | 1,542 | 68.14% | 18.78 | 15.25 (SER) | 86.12% |
| `night_rain_2` | 647 | 520 | 65.01% | 21.90 | 18.37 (SER) | 78.08% |

The equal-drive mean drop from matched source was 25.21 AP points. `night_rain_0` had both the largest AP loss and the lowest proposal recall. The recall measurement shows that its first-stage proposals covered fewer eligible Vehicles, while the full AP metric also depends on classification, localization and score ranking. The four drives cannot isolate the effects of weather or lighting. [Frozen target results](../runs/frozen-target-ap-v4/summary.json)

### Adaptation on the completed held-out drive

All rows use the same 647 frames and 520 eligible Vehicle labels from `night_rain_2`.

| Model | Trainable parameters | Vehicle 3D AP | Change vs. frozen |
|---|---:|---:|---:|
| Frozen | 0 | 65.01% | 0.00 points |
| A3, partial fine-tuning | 73,728 | 60.85% | −4.17 points |
| A4, rank-four adaptation | 3,072 | 63.42% | −1.59 points |
| Proposal heatmap | 1,731 | 65.53% | +0.51 points |

A4 scored 2.57 points higher than A3 with one twenty-fourth as many trainable parameters. Both methods reduced AP on this holdout under the tested schedule. The six fits for the other three holdouts remain pending, so the available results support no across-drive ranking of A3 and A4. [Adaptation results and parity checks](../runs/adapted-night-rain-2/summary.json)

The heatmap update raised top-100 proposal coverage from 406 to 413 of 520 labels. Greedy one-to-one matches increased from 426 to 430, while unmatched detections scoring at least 0.50 fell from 61 to 42. The matched-source gap remaining is 17.86 AP points. The follow-up used a previously examined holdout and one seed. [Held-out heatmap result](../runs/heatmap-night-rain-2-v2/adapted-target-ap.json)

## 5. Uncertainty and limitations

All values in this report are point estimates. The frozen bootstrap has published a partial output. Its frozen analysis resamples whole source sequences and contiguous CMHT blocks. Dusk uses timestamps with 5-, 10- and 20-second blocks. The three night drives use 50-, 100- and 200-frame blocks because their extracted release lacks aligned frame timestamps. The saved heatmap and frozen predictions support a paired interval on this drive. The interval is pending. Consequently, the present results do not establish statistical significance or variability across training seeds. [Uncertainty protocol](../DECISIONS.md) · [Frozen bootstrap](https://www.kaggle.com/code/izhannasir/dsert-cmht-frozen-bootstrap)

The study uses one detector checkpoint, a validation pilot on the source, four target drives, and one training seed. The sensor-matched comparisons still combine differences in sensor hardware, scenes, weather and labels. The wide variation among the three rainy night drives supports reporting drive-level scores. A fraction of lost performance recovered is omitted until the uncertainty around the denominator is available.

## 6. Reproducibility

The detector source is pinned to `158d3e1dce94ce804405ffbc2291351231431541`. The checkpoint hash, pilot manifest, target shard hashes and saved notebook versions are recorded in the repository. The study processed 2.125 GB of distinct source inputs and 24.978 GB of distinct target inputs. Kaggle stores the six target ZIPs as 16.02 GB of private outputs. The datasets, runtime archive, model weights and frame-level predictions remain on Kaggle. [Checkpoint receipt](../runs/checkpoint-verification/summary.json) · [Shard receipts](../runs/cmht-target-shards/summary.json) · [Implementation plan](../IMPLEMENTATION_PLAN.md)

| Experiment | Saved Kaggle version |
|---|---|
| Frozen source S5 | [Frozen Source AP](https://www.kaggle.com/code/izhannasir/dsert-cmht-frozen-source-ap?scriptVersionId=378862318) |
| Matched source SE and SER | [Matched Source AP](https://www.kaggle.com/code/izhannasir/dsert-cmht-matched-source-ap?scriptVersionId=378884624) |
| Four-drive frozen CMHT | [Frozen Target Predictions](https://www.kaggle.com/code/izhannasir/dsert-cmht-frozen-target-predictions?scriptVersionId=378998584) |
| A3 training and held-out inference | [A3 Night Rain 2](https://www.kaggle.com/code/izhannasir/dsert-cmht-a3-night-rain-2?scriptVersionId=379036644) |
| A3 held-out scoring | [Score A3 Night Rain 2](https://www.kaggle.com/code/izhannasir/dsert-cmht-score-a3-night-rain-2?scriptVersionId=379039701) |
| A4 training, parity and scoring | [A4 Night Rain 2](https://www.kaggle.com/code/izhannasir/dsert-cmht-a4-night-rain-2?scriptVersionId=379053730) |

## Conclusion

The frozen detector transferred with lower Vehicle AP on every CMHT drive, even relative to source runs with the same input modalities enabled. On the first held-out drive, A4 preserved more of the frozen performance than A3, but neither recovered the transfer loss. The proposal-head follow-up recovered 0.51 points on the same drive. Consistency across drives remains open.
