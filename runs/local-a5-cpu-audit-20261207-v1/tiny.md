# Nine-frame controlled A5 learning diagnostic

The roster was frozen before A5 execution with the lower median original
ID in each previously specified drive-by-distance group. The groups are
no eligible Vehicle, nearest eligible Vehicle under 20 m, and nearest
eligible Vehicle at least 20 m. Input digests were rehashed. The roster
includes empty and positive scenes, different point counts, distances and
cuboid dimensions, and dusk-retained and night-suppressed radar. Proposal
quality was measured after selection.

| Drive | Original frames in stratum order | Eligible GT |
| --- | --- | --- |
| dusk_clear_0 | 2953, 3258, 3248 | 0, 2, 1 |
| night_rain_1 | 1002, 722, 1480 | 0, 1, 1 |
| night_rain_2 | 343, 330, 256 | 0, 1, 1 |

The bounded runner used fresh original weights and 128 batch-one training
exposures. Nine initial and nine final forwards filled the 146-forward
ceiling. The Phase I checkpoint saved at update 16 received no endpoint
evaluation. Update 32 and update 16 both restored in a fresh process.
Training positives use the approved A5 supervision. Evaluation uses the
sealed eligible Vehicle boxes, masks, and native Waymo AP. Exploratory
box errors use the highest IoU proposal per GT and an IoU-weighted
Hungarian final assignment at 0.50. Signed z, dimensions and wrapped yaw
are prediction minus GT. A zero-overlap candidate provides no useful
geometric correspondence even if it is the numerical maximum.

| Drive | Mean proposal IoU | Mean best final IoU | Vehicle AP | TP / FP / FN |
| --- | --- | --- | --- | --- |
| dusk_clear_0 | 0.278 → 0.401 | 0.082 → 0.361 | 0 → 0 | 0/9/3 → 0/14/3 |
| night_rain_1 | 0.581 → 0.638 | 0.631 → 0.693 | 100 → 100 | 2/17/0 → 2/20/0 |
| night_rain_2 | 0.363 → 0.440 | 0.352 → 0.426 | 52.5 → 52.5 | 1/19/1 → 1/35/1 |
| Pooled | 0.389 → 0.480 | 0.316 → 0.474 | 43.929 → 43.929 | 3/45/4 → 3/69/4 |
| Equal-drive mean | 0.407 → 0.493 | 0.355 → 0.493 | 50.833 → 50.833 | See drive counts |

Pooled median proposal IoU rose 0.566 to 0.602. Pooled recall moved
4/7→6/7 at IoU 0.25, remained 4/7 at IoU 0.50, and remained 1/7 at
IoU 0.70. Proposal localization improved across all three drive means.
Continuous final localization improved, but matched GT and AP stayed
flat and false positives increased. The no-substantial-final-degradation
criterion is mixed because this operating point lost precision.
All gradient, state integrity and restore checks passed.

The previous dusk regression did not recur on these independently selected
dusk frames. At frame 3248, horizontal proposal center error fell 1.383
to 0.662 m and absolute z error fell 1.274 to 0.944 m. Predicted height
was still 2.558 m short. At frame 3258, the tall vehicle went from no
overlapping proposal to a best proposal IoU of 0.258, with 1.058 m
absolute z error and a 2.712 m height deficit. The close vehicle had
proposal IoU 0.655 and final IoU 0.423 at the endpoint. Final matching
still missed all three. Without intermediate evaluation or proposal-to-ROI
lineage, changes cannot be assigned to one phase. No gradient alignment
was measured. Per-drive losses are available. Gradient norms belong to
mixed-drive optimizer updates and do not identify drive-specific gradients.

Phase II sampled 8,192 ROIs across 64 exposures. Native classification
targets were zero for 8,020 and positive (including soft) for 172.
There were 69 valid regression targets. No padding entered regression,
and no empty-proposal fallback occurred. IoU quartiles were all zero,
with maximum 0.931. Native negative sampling is therefore a central
follow-up question. The complete samples remain private.

## Proposed supervision and next decision

The prior audit reviewed the 28 excluded in-region BicycleRider cuboids
on 28 permitted training frames. Retain released class mapping. Use their
projected known footprints to flag ambiguous negative target cells, and
test an overlap-based exclusion of ROI background candidates before
sampling. Define taper/dilation and overlap thresholds with review before
a pilot. Preserve supervised positives where footprints intersect.
The CPU policy fixture confirms positive precedence, zero gradient at a
known excluded negative and valid positive-count normalization.
No production mask ran in this diagnostic. The local release records
do not establish comprehensive background coverage. Require direct
documentation or a manual annotation-support audit before treating a
region as reliable for negatives. Do not use the test scoring bounds as
evidence of annotation coverage.

A narrowly scoped next test should trace each dusk proposal through
ROI scoring and NMS and separate localization gains from confidence and
precision failures. Recommend a CPU analysis of saved detection ranking,
followed only if required by an authorized phase-boundary inference
probe. For planning, measured full update times were 0.836 and 1.130 s
in Phases I and II. Twelve inner folds at 1,024 updates would take about
3.61 hours of update time at these tiny-cache rates, excluding evaluation,
restore and data IO. This is a lower-confidence cost model, not a
production budget or permission to run. Reprice on representative inner
training inputs after scientific review.
