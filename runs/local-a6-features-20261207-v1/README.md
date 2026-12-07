# A6 frozen features and paired LiDAR support intervention

The approved exact roster ran in order, with all 24 frozen forwards
passing the existing independent strict parity tolerance. Both prediction
and proposal labels were exact. Floating point arrays were not universally
bitwise equal. Maximum prediction-box, prediction-score and proposal-box
element differences were 8.106e-6, 1.013e-6 and 7.629e-6. A matching
frozen parameter/buffer digest was observed before and after both runs.
No gradients, updates, downloads or reads from night_rain_0 were needed
for the detector audit. Dataset inventory metadata may contain the
held-out drive; no held-out frame was forwarded or analyzed.

Sparse features used native BZYX indices and measured runtime grid
and channel sizes. Dense BEV was 96×48. Measure occupied-site norms
separately from the fraction of lattice sites present. At dense
locations a site is counted as active if any channel is numerically
nonzero; this differs from input point occupancy. Private per-frame
receipts include channel means, variances, sparsity, object and remaining
site statistics, synchronized timing and IoU/box errors. Object
membership uses native-stride nominal grid centers, not receptive
field extents. Dense object assignment uses the projected XY footprint.
These conventions cannot identify physical background completeness.

| Target / source comparison | VFE occupancy | VFE norm on active sites | Early sparse norm | Late sparse norm | Fused dense input norm |
| --- | ---: | ---: | ---: | ---: | ---: |
| Dusk / SE | 0.398 | 1.005 | 1.236 | 0.947 | 0.745 |
| Night 1 / SER | 0.428 | 0.960 | 1.242 | 1.034 | 0.994 |
| Night 2 / SER | 0.492 | 0.932 | 1.199 | 0.999 | 0.885 |

Ratios use frame medians. The common-range exclusion of the 23.5 m
source anchor preserved the qualitative pattern: early sparse norm
ratios 1.219, 1.224, 1.182 and dense-input norm ratios 0.722, 0.963,
0.858. Dusk's large change is after radar fusion rather than at the
unfused BEV, whose norm ratio was 0.988. Runtime supports the planned
shape inventory; nominal object support at deep layers was often
saturated due to spatial convolution. Do not interpret it as physical
LiDAR returns. Frame-wise medians and MAD-standardized differences are
in report/results.json. No voxel-wise significance tests were performed.

## Controlled intervention

The authorized 12 thinned forwards ran after the full seal passed.
Seed is the first 32 bits of SHA-256 of the UTF-8 string 2026:FRAME.
NumPy MT19937 chooses floor(N/5) original indices without replacement.
Sort retained indices and preserve original order. The derived local
arrays are hash-recorded and substituted only in LiDAR loader reads,
before the native sentinel and voxelization. SE/SER retained-index
digests match per source frame. Across pairs GT, modality policy and
original file digest match. Mean points were 45,404→9,080.3. Median
anchor density was 89.22→17.25 returns/m³, compared with target medians
19.47, 52.57 and 23.44. This does not reproduce the real sensor.

| Source mode | Best proposal IoU mean | Best final IoU mean | Proposal recall 0.25 / 0.50 / 0.70 | Final matched GT | Unmatched detections |
| --- | --- | --- | --- | --- | --- |
| SE | 0.750→0.632 | 0.778→0.667 | 13/13 / 13/13 / 9/13 → 12/13 / 11/13 / 5/13 | 13→11 | 29→31 |
| SER | 0.750→0.576 | 0.777→0.601 | 13/13 / 13/13 / 9/13 → 11/13 / 9/13 / 7/13 | 13→10 | 33→40 |

Mean best proposal IoU declined on all six paired frames in both
modes. Equal-sequence means moved 0.764→0.657 and 0.762→0.614.
The paired summaries retain actual density and IoUs per GT, with
per-object center/dimension/yaw errors and confidence retained in the
private frame receipts. Unmatched detection counts use exploratory
geometric assignment and do not establish physical false alarms.

A, reduced source support causes poorer localization: **supported**
on the six frames for this intervention. B, occupied-site feature
distributions differ: **supported descriptively**, especially early
sparse layers, without a general population inference. C, feature
differences are associated with reduced proposal quality:
**inconclusive** as an independent association, because density,
coordinates and features co-vary and the roster is small. D, thinning
resembles measured target changes: **partially supported**. VFE occupancy
fell to 0.345 of baseline versus target ratios 0.398–0.492, and early
sparse norm rose to 1.147 versus 1.199–1.242 target. The fused dense norm
stayed near 0.984. It did not reproduce dusk's 0.745 or night 2's 0.885.
The perturbation establishes sensitivity, not an explanation for the
entire CMHT gap.

## Resources and recommendation

Full run: 35.11 s wall, 4.343 s synchronized forwards with hooks,
2,156,881,920 B peak PyTorch allocated, 2,499,805,184 B reserved,
5,549 MiB peak device and 8,438,708 KiB peak RSS.
Thin run: 27.72 s wall, 1.962 s synchronized forwards with hooks,
691,375,104 B allocated, 878,706,688 B reserved, 4,376 MiB peak
device and 8,432,500 KiB RSS. Both exited zero and recovered no
training or optimizer state because the detector stayed frozen.
Figures in report/ are 300 dpi PNG plus SVG.

**Density-aware training is better justified than selective backbone
adaptation at this point.** A follow-up candidate is a scoped source
training comparison with deterministic support reduction and unchanged
native positive and regression targets. Compare a fixed mixed original/
reduced-source exposure schedule against a matched unthinned schedule.
First test whether the intervention improves low-support proposal recall
with no material unthinned degradation. Require distinct source sequence
validation and then target fold isolation. Keep GT, calibration,
camera/radar inputs, inference recipe and annotation-support decisions
fixed. This is a new training proposal requiring scientific and runtime
approval. Rate and schedule must be fixed before scoring.

Late conv4 (1,992,448 parameters), conv_out (49,408), and the 2D backbone
(4,576,768) were inspected. Map-to-BEV is parameter-free. No isolated
failure at any candidate establishes a trainable group or justifies an
alignment loss. If a future approved test targets a late feature module,
use native detection losses through the frozen downstream heads with
normalization frozen and budget backward activations separately. The
inference receipts do not bound that activation memory. Overfitting
across three development drives and uncertain target negatives remain
material risks. No backbone intervention was run or selected.
