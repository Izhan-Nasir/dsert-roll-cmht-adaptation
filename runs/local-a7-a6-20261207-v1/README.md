# A7 result and A6 protocol proposal

The CPU-only A7 pilot completed within 120 seconds at 22.20 seconds
wall and 541,224 KiB RSS. It used the prespecified width-only fold
protocol. Night rain 0 was excluded and no NMS or model forward ran.

| Validation drive | Fitting matches | Multiplier | Native AP before → after | ΔAP | Matched GT before → after | Unmatched GT before → after |
| --- | --- | ---: | --- | ---: | --- | --- |
| dusk_clear_0 | 1,376 night 1 + 426 night 2 | 0.883905 | 66.440 → 65.364 | −1.077 | 1,332 → 1,311 | 362 → 383 |
| night_rain_1 | 1,332 dusk + 426 night 2 | 0.947794 | 68.140 → 69.791 | +1.651 | 1,376 → 1,397 | 166 → 145 |
| night_rain_2 | 1,332 dusk + 1,376 night 1 | 0.941475 | 65.015 → 65.049 | +0.034 | 426 → 427 | 94 → 93 |

Mean gain was +0.203 AP points. Two drives gained. The mean fell
short of +2 and dusk exceeded the permitted 1-point loss. Archive
A7 without a multiplier search. This was an output calibration pilot,
with three development drives that informed the candidate. Median
width errors among matched boxes were −0.020→−0.235 m, +0.248→+0.145 m
and +0.233→+0.114 m. Changing match membership can influence these
medians. Median best final IoU across all GT moved 0.702→0.675,
0.679→0.703 and 0.674→0.696. At native cutoff 0.50, dusk precision/recall
both fell, night 1 both rose, and night 2 stayed unchanged. Full 101
native score cutoff curves and IoU quantiles are in a7-results.json.

## A6 paths and expected shapes

The original checkpoint was loaded on CPU for the inventory. All
1,320 state entries matched, with 121,712,405 parameters. Shapes below
are derived from the active source and released grid; runtime validation
of each shape is an acceptance check. Sparse grids are Z,Y,X, and
N varies by input. Strides are horizontal relative to input voxels.

| Hook | Capture | Expected shape | Stride | Parameters |
| --- | --- | --- | ---: | ---: |
| lidar.vfe | voxel_features and voxel_coords | N×4 and N×4 | 1 | 0 |
| lidar.backbone3d.conv1 | sparse output | N×16 on 41×768×384 | 1 | 27,840 |
| lidar.backbone3d.conv2 | sparse output | N×32 on 21×384×192 | 2 | 124,864 |
| lidar.backbone3d.conv3 | sparse output | N×64 on 11×192×96 | 4 | 498,560 |
| lidar.backbone3d.conv4 | sparse output | N×128 on 5×96×48 | 8 | 1,992,448 |
| lidar.backbone3d.conv_out | sparse output | N×128 on 2×96×48 | 8 | 49,408 |
| lidar.map_to_bev | spatial_features | 1×256×96×48 | 8 | 0 |
| lidar.backbone2d | pre-fusion spatial_features_2d | 1×512×96×48 | 8 | 4,576,768 |
| lidar.backbone2d_radar.fusion | prehook split and fused output | 1×1024×96×48 → 1×512×96×48 | 8 | 4,718,592 |
| lidar.lidar_radar_union | sparse feature union outputs | variable active site counts by scale | 1/2/4/8 | 76,288 |
| lidar.dense_head | prehook spatial_features_2d | 1×512×96×48 | 8 | 486,731 |
| lidar.dense_head.shared_conv | activation | 1×64×96×48 | 8 | 295,104 |

The shared convolution count is a subset of the full dense head.
Use one frozen detector, FP32 eval, batch one, no grads, TF32 or
autocast. Compare recorded input identities with shard receipts and
verify unchanged parameter and buffer digest. Require correct sparse
coordinate order and exact modality checks at every frame. In the
night path the fallback invokes the same dense fusion convolution
with a zero radar half; the natural radar extractor itself is skipped.
Observe union, fused BEV and dense input separately.

The exact roster is in a6-roster.json. Four targets per drive are
midpoints of four distance-ranked bins over distinct frames with a
Vehicle at <20 m and 10–20 m³. Select the nearest representative per
frame. The six source anchors minimize log range/dimension distance
to two anchors per drive in turn with distinct source sequences.
The sixth source anchor uses the prespecified relaxation to <40 m
when no additional distinct sequence qualifies inside 20 m, and is
at 23.5 m. Analyze this pair as outside primary common range or report
a sensitivity without it. Each source frame runs SE and SER. Compare
dusk with SE and night with SER, rather than pooling their radar
conditions. The result is exactly 24 forwards.

Capture sparse indices as well as feature sums, squared sums, norm
quantiles, zero fractions and counts. Report both per-site statistics
conditional on active coordinates and active sites per available cell.
Restrict object summaries to GT cuboid support with full released tilt
where present and report no-site cases separately. At BEV use XY
footprints and separately report pre-fusion occupancy, valid cells,
activation statistics and object versus non-object spatial support.
Use comparable range, volume and azimuth bands. Pair cached and
probe proposal IoU and expose deviations under the existing numerical
contract. Aggregate by frame, source sequence and target drive.
Treat background as remaining spatial support, with annotation
completeness unverified. No voxel-wise pseudo-replication. Do not
infer harmful shift from separability alone.

Request 24 forwards, 120 seconds CPU/GPU wall with default timeout tail,
at least 7,500 MiB free device and 8 GiB available host memory.
Expect roughly 30–60 s from earlier setup and forward measurements
including aggregation. Prior frozen four-frame predictions used a
different measurement window; A5's peak 7,370 MiB included optimizer
and backward, so it is a conservative planning reference, not a
measured A6 peak. Keep per-hook summaries on device, avoid retaining
full maps beyond one forward and record actual peak allocated,
reserved, total device and host memory. This plan was not executed.

## Separate source density perturbation

Use the same six original source anchors in SE and SER. Within each
frame/mode use the unthinned A6 result as its paired reference only
if checkpoint, preprocessor, detector inputs and numerical identity
match. Otherwise repeat baseline under the same invocation and
declare an increased budget. Use one deterministic LiDAR condition
per pair, retaining samples by fixed seeded hash of original point
ordinal and frame digest before VFE, with no new points. Predeclare
a retention fraction of 0.20 (near the middle of observed 0.13–0.25
target/source density ratios in the 0–20 m, 10–20 m³ stratum).
Do not condition the transform on GT. Record actual retained points
and achieved support per box. Use unchanged camera/radar/calibration,
GT, point coordinate and sentinel behavior. Score paired per-GT best
proposal IoU, recall, occupied sites and regional density. This is a
point-support sensitivity diagnostic, not a CMHT sensor simulation.
A native ray-angle or angular bin perturbation needs scan-pattern
evidence; intensity and angular timing equivalence remain unverified.

With reusable A6 baselines, request 12 new forwards under 120 seconds
(24 total if new baselines are necessary and approved). Paired
differences can characterize the effect of the controlled thinning
intervention on those source frames. They cannot identify the cause
of real cross-dataset transfer loss. No thinning or adaptation ran.

## Recommendation

Proceed only to the frozen A6 feature audit after approval. The four
to seven-and-a-half-fold object-support gap and pre-ROI proposal loss
justify separating occupancy effects from conditional feature shift.
A6 backbone training would require an observed feature failure and
a defined objective. Keep A5 paused and A7 archived. Physical calibration,
annotation coverage and the opposing dusk width bias remain limitations.
