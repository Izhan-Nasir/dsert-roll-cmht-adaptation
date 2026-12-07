# Frozen DSERT-RoLL to CMHT domain-shift audit

The original frozen transfer loss remains 27.783 AP points, from
86.918 source S5 to 59.134 equal-drive target. The matched source
modality contrast was 2.572 points. The 25.211-point residual is not
a causal decomposition. New analysis reads every sealed source
sequence (352 frames, 22 sequences) and only the three permitted
development drives (5,888 frames). Night rain 0 was excluded. Preserve
the original study and A5 branches and seals.

Run cards: audit.py reads frozen sealed boxes, point counts and scores;
released.py reads original eligible-frame development labels; points.py
reads 48 prespecified raw point arrays; matched_density.py stratifies
the sealed per-box point counts. Source the pinned environment and hide
CUDA for all commands. The native run took 22.48 seconds in its final
pass, with under 600 MiB peak host RSS. Other scans each took under
five seconds. No dataset download, detector forward or training ran.
No environment or upstream changes were made.

## Geometry and sensor evidence

| Population | Vehicle, all / scoring region | Median L × W × H (m) | Median center Z (m) | Median yaw-box bottom Z (m) | Median range (m) |
| --- | ---: | --- | ---: | ---: | ---: |
| Source | 519 / 504 | 4.722 × 2.115 × 1.750 | −0.792 | −1.677 | 37.365 |
| Dusk | 5,187 / 1,694 | 4.769 × 2.177 × 1.832 | −0.228 | −1.153 | 18.397 |
| Night rain 1 | 6,015 / 1,542 | 4.433 × 1.832 × 1.568 | −0.639 | −1.396 | 10.807 |
| Night rain 2 | 1,873 / 520 | 4.454 × 1.868 × 1.602 | −0.464 | −1.254 | 15.825 |

All counts refer to annotations available on the verified frame
populations. Geometry summaries retain means, standard deviations,
quantiles, matched distance/size groups and circular quantities in
radians. Linear yaw quantiles are descriptive and depend on the wrap
origin. Source roll/pitch is unavailable in the seven-parameter boxes.
Do not interpret the source cached zero placeholders as measured tilt.
Target full-orientation bottoms and the original category mix are in
released.json. All 302 dusk cuboids at least 4 m high were annotated
Truck. The tallest was a 4.613 m Truck with a full bottom of −0.987 m.
This is consistent with a subtype difference, subject to physical
annotation validation. No such tall cuboids were present on the two
night drives. Extreme frames remain in the analysis.

Source annotation audit already compared location, L/W/H and heading
against released box fields. CMHT uses geometric xyz centers, local
length/width/height, LiDAR x-forward/y-left/z-up in metres and active
ZYX rotations. Independent SciPy corner construction agreed with the
converter to 7.2e-15 m. Target camera rotations had determinant 1 and
orthogonality residual below 1.2e-15, with homogeneous bottom rows
and inverse-composition residual below 1.2e-16. These are algebraic
checks. Earlier measured camera overlay geometry and camera/radar
transform conventions are in the local CMHT geometry run. Absolute
mounting heights, physical extrinsic accuracy and dusk Doppler
equivalence remain unverified. The near-ground proxy is the 10th
percentile of z at 5–15 m in the front sector, not a fitted road plane.
Its sample medians were −1.623 m source and −1.535, −1.536 and −1.518
m on the targets. This does not justify a global vertical offset.
A new extreme-frame visual overlay or independent physical calibration
check was not executed.

The raw-point sample selects the midpoint of 12 equal rank bins in
sorted frame identity per cohort, before examining point outcomes.
Total verified input volume was 45,504,048 bytes. The initial yaw-only
comparison returned five discrepancies against sealed full-orientation
point counts. Recounting independently in each original oriented box
matched every sampled sealed count. The yaw-only receipt is retained.

| Cohort | Median pre-sentinel points | Median occupied 3D voxels | Median occupied BEV cells |
| --- | ---: | ---: | ---: |
| Source | 45,326 | 15,109 | 8,271 |
| Dusk | 50,445 | 5,708 | 4,684 |
| Night rain 1 | 57,048 | 6,420 | 4,080 |
| Night rain 2 | 57,442 | 6,826 | 4,539 |

Occupancy uses the released point range and voxel size before
point/voxel caps. See points.json for geometry, angular bins, intensity
and points per occupied voxel. Intensity units and transfer functions
are not established. Total points do not imply equal effective spatial
coverage. In the full sealed GT stratum below 20 m and 10–20 m³,
median points/m³ were 127.9 source (57 GT), 19.1 dusk (807), 32.1
night 1 (1,256) and 17.1 night 2 (323). At 20–40 m in the same
volume stratum they were 9.50, 4.62, 5.27 and 3.81. This uses broad
matched strata, not individually matched objects or a sensor-only
effect. SE supplies the radar-retained source performance comparison
and SER the radar-suppressed comparison. Source LiDAR measurements
are unchanged by these ablations.

## Frozen model errors and oracle diagnostics

| Condition | Proposal recall 0.50 / 0.70 | Final AP at IoU 0.30 / 0.50 / 0.70 | Median final width error (m) |
| --- | --- | --- | ---: |
| SE | 91.67% / 59.52% | 89.179 / 87.223 / 56.061 | +0.030 |
| SER | 91.27% / 59.52% | 85.295 / 83.386 / 52.834 | +0.042 |
| Dusk | 76.51% / 38.55% | 67.499 / 66.440 / 31.915 | −0.041 |
| Night rain 1 | 86.12% / 29.38% | 74.318 / 68.140 / 16.621 | +0.256 |
| Night rain 2 | 78.08% / 30.00% | 74.909 / 65.015 / 18.176 | +0.237 |

Best per-GT geometry is selected at maximum positive IoU. Zero-overlap
GT is retained with IoU zero and no interpretable error vector.
Proposal curves span 0.10–0.90. Final AP at 0.30 and 0.70 is exploratory.
Lower target proposal recall is visible before ROI. A larger AP drop
at strict IoU and night width errors support a localization component.
Confidence, proposal coverage and ROI effects are not fully separated.
Summary JSON includes every tested stratum, including zero and low
point-count strata. Per-GT error vectors are computed during the scan;
the committed artifact preserves aggregate distributions.

Oracle matching is one-to-one Hungarian on original final overlap
at IoU ≥0.10, with ≥0.30 sensitivity. Hold correspondence, initial
evaluation mask, box count, labels and scores fixed. Correct only
the named matched fields. Unmatched boxes/GT remain. Re-evaluate
with native Waymo IoU 0.50. These GT-dependent measurements neither
benchmark a deployable model nor establish a guaranteed upper bound.

| Drive | Dimensions only ΔAP | Z only ΔAP | XY only ΔAP | Yaw only ΔAP | Combined ΔAP |
| --- | ---: | ---: | ---: | ---: | ---: |
| Dusk | +0.132 | +0.304 | +0.542 | +0.366 | +1.740 |
| Night rain 1 | +2.791 | +1.675 | +2.997 | +0.039 | +4.863 |
| Night rain 2 | +5.831 | +0.470 | +0.521 | +0.177 | +7.782 |

At the stricter association threshold the dimension effects hardly
changed, and combined effects were +0.798, +4.389 and +7.554.
The dimension result replaces all dimensions, so it does not establish
the AP impact of width alone. Modest combined shifts cannot account for
the full transfer loss. Geometry correction cannot recover objects
with no candidate. Do not attribute all loss to annotation conventions.

## Next approval

Recommend A7 as the next narrowly scoped **exploratory** test. Fit one
width multiplier from each of the two training drives as the median
log(GT width / predicted width) using native-region Vehicle boxes with
one-to-one IoU ≥0.50 matches. Take the equal-drive mean of the two log
multipliers and exponentiate. Apply to all eligible saved predictions
on the third development drive. Keep every other box field, score,
label and count fixed. Repeat for all three internal validation drives.
Predeclare acceptance at +2.0 mean AP points, positive changes on at
least two drives, and no drive loss greater than 1.0 point. Dusk has
opposite width bias, so this may fail. Report all splits and paired
block sensitivity before any adoption. Request 120 seconds CPU-only
for three fits, three corrected native AP evaluations and receipt
verification. Any bootstrap extension needs its own estimate.
No A7 validation ran. This is output-space calibration.

A6 is an alternate diagnostic. The previous exact checkpoint receipt
matched all 1,320 state entries in a 121,712,405-parameter model.
VFE is the voxel aggregation path. Inspect lidar.backbone3d sparse
x_conv3/x_conv4 and encoded spatial indices, map_to_bev output and
lidar.backbone2d dense maps. Observe the corresponding radar VFE,
3D/2D modules and LiDAR/radar union, image/thermal backbones and ROI
crossattention, dense head and ROI predictors. Prefer hooks on late
3D and BEV features and aggregate on device. Keep sparse coordinate
support separate from conditional feature statistics. Equal-weight
sequences and drives and use shared spatial/range strata for object
and background summaries. Compare channel moments, norms, sparsity
and low-dimensional covariance. Any classifier must split by sequence
or drive. No claim of performance impact follows from visual separation.
Request a separate 24-forward proposal only if needed: six source
frames across sequences in SE and SER, four per development drive.
Use FP32, no gradients, a five-minute ceiling and 7,500 MiB free.
Existing timings support an indicative 20–60 seconds including setup
and summaries, with peak device use to be verified on that run.
Do not inject synthetic points or adapt the backbone on this evidence.
