# A5 CPU supervision audit and execution gate

This exploratory extension starts from the completed M5 branch. The first
CPU audit held out `night_rain_0`. The target reads were restricted to the
three training drives. The S5 comparison used the 352 sealed source
outputs. No new detector forward, optimizer update or GPU test ran.

## Observed supervision and detection evidence

Top-100 proposal recall is class-agnostic. GT is the sealed Vehicle scoring
population. IoU and fixed-cutoff matching are independent exploratory
geometric diagnostics, with no replacement of the primary Waymo AP.

| Frozen predictions | GT | Recall 0.25 | Recall 0.50 | Recall 0.70 | Median best proposal IoU |
| --- | ---: | ---: | ---: | ---: | ---: |
| Source S5 | 504 | 97.62% | 91.67% | 59.52% | 0.729 |
| dusk_clear_0 | 1,694 | 82.05% | 76.51% | 38.55% | 0.670 |
| night_rain_1 | 1,542 | 96.04% | 86.12% | 29.38% | 0.639 |
| night_rain_2 | 520 | 90.58% | 78.08% | 30.00% | 0.647 |

Median matched final IoUs were 0.759 on S5 and 0.726, 0.692 and 0.699
on the training drives. Their median matched confidences were 0.667,
0.707, 0.655 and 0.413. These condition on a match. The [audit](audit.json)
also preserves unmatched counts, GT dimension/center and point-count
quantiles. Target median GT vertical centers were −0.228, −0.639 and
−0.423 m versus −0.792 m on source. Native targets use geometric center Z.
Raw pose conversion and the nine real target encodings checked here agree
with the stored geometric centers. The observed Z distributions alone
do not establish annotation-offset error.

A sorted, regular 24-frame sample per cohort gave median frame point counts
45,383 on source and 49,896, 57,188 and 57,541 on the three target drives.
Raw intensity medians were 3, 9, 8 and 6. These samples establish an input
distribution difference. Intensity calibration and its effect on AP remain
unresolved. Counts include different scenes and sensor returns.

## Material issues that block GPU execution

1. The native box filter keeps a box if any corner is in range. CenterHead
   then clips center coordinates to the feature map. There were **798 boxes
   with centers outside the actual grid** that survived the corner
   filter among 7,768 native GT in these training drives. Of these, 797
   were Vehicles. Center clamping turns them into boundary positives and
   trains regression toward a clamped XY encoding. Three
   same-frame regression-slot collisions were counted after clamping. The
   raw labels and scoring population are intact. Review a center-in-domain
   dense assignment rule and separately decide how to handle unresolved
   same-cell targets. Quantify both changes on training-only frames before
   accepting them. No masking rule has been adopted.
2. Native CenterHead uses one head with Vehicle, Pedestrian and Bike
   heatmaps and retains all three classes. The inspected target folds have
   zero mapped Bike positives and 125 mapped Pedestrian positives. Night
   rain 1 contains 28 annotated BicycleRiders inside the scoring region
   that the current converter excludes from supervision. It also contains
   56 BabyCarts and one FireHydrant there. Missing labels and unsupported
   classes are indistinguishable from many native background locations.
   The released data cannot resolve unknown annotation completeness.
   Review support for the Bike channel and background masking on known
   out-of-taxonomy objects. A taxonomy or loss-mask change requires
   approval and separate fixture verification. Vehicle scoring stays fixed.
3. Empty GT yields zero heatmaps and regression masks. This supplies
   negative heatmap supervision and zero positive localization terms.
   Native CenterHead creates one zero-sized, label-zero ROI when all
   proposals are filtered. The ROI sampler repeats background indices
   on zero overlaps. There were seven already-cached empty proposal
   frames in the three training drives. This is not a valid proposal
   for Phase II pooling. The overlay stops and records the failing
   episode. Approve a Phase II policy for this case, such as retaining
   dense supervision and omitting the undefined ROI term on that exposure.
   No frame substitution, loss rewrite or skip is active.

The pinned `centerpoint_head.py` draws a Gaussian at the integer stride-8
cell center and encodes fractional XY, geometric Z, log dimensions, and
cos/sin yaw. The decoder uses the inverse XY transform, direct Z, exp
dimensions and atan2. The native dense loss weights are 1.0 heatmap and
2.0 localization with unit code weights. Native LoGo selects 128 ROIs,
class-matches before IoU sampling, targets 50% foreground where available,
sets regression positive at IoU >0.55, interpolates classification targets
from 0.25 to 0.75, and includes corner loss on foreground. Its cls/reg/corner
weights are 1.0. No native thresholds or weights were changed.

Real training-only target images for dusk/90, night 1/0 and night 2/0
showed three Vehicle heatmap peaks on each frame. Native heatmap
index and regression checks reconstructed all nine boxes, with maximum
XYZ/dimension difference 5.92e-6 m. Original sensor views and target plots
are private under `~/dsert-build/private-A5-supervision-20261207-v2`.

## Implementation and CPU verification

[Opt-in overlay](../../overlays/dsert_a5.py) freezes every parameter except
convolution weights and biases selected by module type on four exact roots.
The original checkpoint matched the instantiated architecture. Dense
`shared_conv` and `heads_list` contribute **485,963 parameters across 22
tensors**. ROI `cls_layers` and `reg_layers` add **264,200 across 8 tensors**,
for **750,163 across 30 tensors** in Phase II. Exact names and shapes are
in the audit. BatchNorm affine parameters, running state and dropout remain
frozen or in eval mode. Native target branches are set locally and restored
on exit. The dense head receives gradients outside the frozen feature
boundary. Its native decode/NMS executes without gradients and supplies
the same current proposal tensors to LoGo target assignment. No proposal,
threshold, sensor or upstream source changes are present.

Pinned head fixtures on CPU produced finite, nonzero heatmap, localization,
ROI classification, regression and corner losses, and gradients in all
selected tensors. Normalization/dropout mode, phase routing, optimizer/RNG
serialization, and refusal of incomplete GPU approval passed CPU checks.
This is not GPU gradient evidence. The first CPU constructor attempt and
first head fixture failed for CPU placement and a test arithmetic issue,
respectively. Both were corrected and their logs remain available.

## GPU diagnostic proposal pending supervision resolution

Use one freshly loaded detector, hold out night 0, and use only the three
audited training frames. Run 4 dense-only and 4 joint updates with four
batch-one exposures each. Use released FP32, TF32/autocast disabled, native
losses, AdamW 1e-4, zero weight decay and seed 2026. The 41-forward ceiling
includes baseline and activation parity, 32 exposures, and three final
quality forwards. Stop at 5 minutes including fresh-process restore.
Require frozen digest and modality checks, positive finite component
gradients, effective changes, and measurable train-set quality. The
proposed tiny-set gate is +0.02 mean best proposal IoU or a higher matched
GT count, with neither increased false positives nor fewer matches.
This gate is diagnostic and uses training frames only.

Previous production M4 measured peak allocated PyTorch memory 3.489 GB
and 8,350 MiB total device use. A5's 750,163 FP32 parameters, gradients and
two Adam moments account for roughly 11.5 MiB total before activation and
workspace differences. A5 CUDA peak is unmeasured. The proposed guard is
9,000 MiB free device memory and 8 GiB available host memory. The read-only
RTX 3080 snapshot reported 8,205 MiB free. M4 timing supports a five-minute
pilot with margin for the older environment and independent restore.
Independent native parity may encounter the previous numerical variability.
Keep the original tolerances and preserve any failure.

Approval must resolve the recorded supervision issues and match the final
CPU evidence before using `run-gpu-diagnostic.sh`. No GPU authorization
was created. Test success would authorize review of a separate inner
validation budget, subject to user approval.

## Nested validation proposal

Within each of the four original outer folds, make three inner held-drive
splits. Train on the other two drives with equal expected drive weights.
All 12 fits start with the original checkpoint. Run CenterHead through
update 256, then enable ROI predictors without resetting the dense
optimizer moments. Use checkpoints at 64-update boundaries, including
256, 512 and 1,024. Score prespecified durations against each inner
drive's sealed frozen baseline, then select within that outer fold.
Candidate rules are +2 AP points mean recovery, gains on at least two
inner drives, no material collapse on the third, proposal/detection
evidence, and stable resources. Agree in advance on the numeric collapse
rule (proposed −2 AP points or worse) and a duration tie rule (proposed
shortest duration on exact ties). Report uncertainty and every drive.
No outer evaluation influences selection. If the gate fails, retain frozen
for that fold and preserve the diagnostic.

If inner validation passes, request a measured budget for four new fits,
trained on all three original outer-training drives from the original
checkpoint. Score the sealed roster once, with unchanged Waymo contract
and paired intervals. Any A5 result remains exploratory because the
original study's outer outcomes were already observed.
