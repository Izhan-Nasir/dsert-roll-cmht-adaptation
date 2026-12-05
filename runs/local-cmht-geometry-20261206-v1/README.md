# Bounded local CMHT conversion and geometry audit

All four extracted MacDrive containers passed exact archive size and HTTP
range checks. The original indexer and manifest serializer reproduced
all four SHA-256 digests, preserving 9,013 label IDs and 8,996 eligible
IDs. [Counts, exact exclusions and digests](manifest-summary.json) and
[member receipts](acquisition.jsonl) distinguish downloaded members and
scope from archive sizes. The 17 exclusions retain the missing_ir reason
code. These are night_rain_0 IDs 630–633, 1510–1513, 3220–3223 and 4531,
and night_rain_1 IDs 575–578.

The 12 original geometry frames and shared metadata used 29,891,125
verified ZIP response body bytes plus the 5,061-byte author projection
example and small metadata probes. CRC and member sizes were checked
against the digest-verified archive index and new SHA-256 sums recorded.
The earlier repository receipts give sample point counts, image sizes and
annotation counts, which all matched. They do not provide standalone
SHA-256 for every earlier sensor file. Camera calibration SHA-256 matched
the prior record. Acquisition used two workers and finished in roughly
4m22s. Private workspace usage was about 97 MB including preserved trial
products, well below 2 GB. The converter took 0.72 s in its successful
run with peak RSS 113,184 KiB. The first run had produced geometry
products but failed when my receipt tried to serialize a NumPy count.
The retry converted the count to a native integer and used new private
output paths.

## Coordinate and feature contract

- The project converter emits DSERT-layout processed_data, ImageSets
  and per-drive label.pkl files. It keeps the native CMHT vehicle LiDAR
  coordinates: +x forward, +y left, +z up, right-handed, in metres.
  Published LiDAR-to-camera matrices map that frame into image camera
  coordinates. Positions and lengths are unchanged. No mounting-height
  or pitch correction was applied.
- Box position is the geometric center. The dimensions follow scale
  x/y/z as length/width/height along local axes. Yaw is the native
  z-axis rotation in radians. The publisher's independent ZYX example
  and the explicit Rz Ry Rx implementation agree. The seven-parameter
  loader candidate carries yaw only; full roll, pitch, yaw, original
  classes and both corner sets remain in private audit files.
- LiDAR records are float32 x/y/z/intensity with original measurement
  values and no invented channels or rescaling. The three dusk radars
  are float32 x/y/z/doppler mapped directly from the release radial
  velocity field vr. The author reports that translation was applied at
  recording time and the released calibration is zero. Passing the
  same LiDAR-to-thermal transform for the aligned radar causes the
  upstream inverse composition to implement identity. No translation is
  applied twice. Nearest LiDAR medians in the three dusk frames were
  0.567, 1.043 and 4.317 m and are scene/timing diagnostics. Doppler sign
  and unit equivalence to DSERT are still unverified. Night radar is
  retained only in raw audit storage.
- RGB PNG bytes are preserved. Grayscale thermal PNG values and bit
  depth are preserved with identical channels replicated losslessly for
  the upstream HWC collator. K and LiDAR-to-camera extrinsics are
  unchanged. No additional distortion coefficients were assumed or
  undistortion applied. The configured upstream RGB resize is handled
  during input preparation. Event is absent by design.
- Sequence name and sample_idx carry original drive and frame identity.
  sequence_len bounds the original ID range. The identity pose is only
  a local-frame interface value for the pinned zero-sweep loader; it
  carries no world pose and the target launcher rejects multi-sweep use.
  Missing timestamps are not synthesized. The source sample's earlier
  exact sensor data was used only as the ground-proxy reference.
- Car, Truck, Van, Bus and LongVehicle map to Vehicle; Pedestrian
  remains Pedestrian. Original class labels are retained. The Bike
  detector head is unchanged.

## Geometry and synchronization

[Geometry metrics](geometry.json) record all 12 frames. Synthetic checks
covered rigid transforms and inverse, box centers, dimensions and yaw,
corner round trips, calibration inversion, projection before and after
resize, and positive depth. Independent OpenCV pinhole projections
agreed within 1.55e-11 px on corners deeper than 1 m. The directly
fetched publisher reference matched full cuboids and its projections
agreed within 1.88e-12 px on the same domain. These discrepancies
measure arithmetic consistency, not physical calibration error.

All twelve [private RGB, thermal and BEV sheets](private-overlay-receipts.json)
were inspected. Dusk frame 90 showed three boxes in RGB and two in
thermal. The vehicle in night_rain_2 frame 326 was markedly clipped
by the left thermal edge, consistent with the earlier review. Night
frames 1878, 4576, 952, 2047 and 668 show forward LiDAR returns with
no forward camera boxes. In these thumbnails, sampled roadway and
vehicle geometry did not show a gross left/right or depth reversal.
Night glare, clipped boxes, and areas without forward labels prevent
an independent physical calibration or label-completeness claim.
Only nine of the 26 sampled Vehicle annotations fall inside the
proposed common region. This sample does not establish region-wide
annotation support across drives.

There were 26 cuboids, with two tilted boxes in night_rain_1. Maximum
yaw-only corner displacement was 0.273708573 m; mean per-box maximum
across all sampled boxes was 0.01233 m. night_rain_1 roll ranged
0 to about 0.0073 rad and pitch from -0.1047 to 0 rad. The
remaining sampled rolls and pitches were zero. The local road-height
proxy at 10 m was -1.63 m in the source and -1.38 to -1.09 m in the
target samples. Forward slopes were about -0.10 degrees for the source
and 1.90 to 4.21 degrees for the target. Scene grade and sparse fitting
confound these estimates. Camera optical axes in LiDAR coordinates
were -3.37 and -3.10 degrees for source RGB/thermal versus -8.68 and
-8.21 degrees for target. These are extrinsic angles, not independently
measured mounting pitch.

Dusk had 4,929 strictly monotone ticks per stream, median LiDAR step
100 ticks and 126 LiDAR gaps above 200 ticks. Radar minus LiDAR ranged
-48 to +49 ticks, median -6. RGB minus LiDAR ranged -48 to +5, median
+2; thermal ranged -36 to +27, median +2. The 100-tick median is
consistent with milliseconds at the paper's nominal 10 Hz. The
extracted metadata does not confirm tick units or epoch. No timestamp
member appeared in any night archive directory; the night READMEs
explicitly report missing timing. Frame-file correspondence and prior
author-reported camera synchronization remain distinct. Ten-second
night bootstrap blocks are blocked pending recovered, verified timing
or a scientific decision. Options include validating an exact
extracted-ID-to-bag-timestamp join under separate acquisition approval,
or reviewing an explicitly frame-count-based block sensitivity analysis
without labelling blocks as seconds. The approved radar policy stays
in force.

## Evaluator and next execution

[CPU fixtures](evaluator-fixtures.json) used the pinned native Waymo
metric operator and config. Positive GT with empty predictions yielded
zero. Empty GT was explicitly unestimable. Boundaries and identical
masks passed. Synthetic differences in original difficulty and
point counts did not alter the provisional common Level-1 population.
Repeated blocks had distinct IDs and retained empty-prediction GT.
Raw AP is on a 0–1 scale and the fixture converts to AP points by
multiplying by 100. The native build's perfect result is about
1.0000001 due to floating error. The empty-prediction fixture calls the
native operator directly because the released Python wrapper calls
max on an empty score array. No study AP or scientific contract was
finalized.

All 12 samples loaded and collated on CPU using the unchanged detector
dataset class with the approved overlay flags. The future
[target launcher](target-smoke-command.sh) supports explicit frame
choices, state hash checks and sampled GPU resources. Proposed frames
are dusk 90, night_rain_0 0, night_rain_1 0 and night_rain_2 326.
Propose a combined five-minute serial execution ceiling after approval,
checking for 8–10 GiB host RAM and comparable available RTX 3080 VRAM
to the source smoke tests. The target GPU peak remains unmeasured.
No target model forward ran.

For the full Vehicle tilt audit, the 8,996 eligible label members sum
to 2,659,144 compressed and 7,917,352 extracted bytes before directory
and range overhead. The offline tool is scripts/cmht_label_orientation_audit.py.
Repeated parsing and corner calculations on 9,000 cached sample labels
took 1.14 s, a CPU microbenchmark only. Allow minutes for full local
label audit; network requests will dominate. At the sample request rate,
individual remote member retrieval with two workers would take hours.
Plan contiguous label-only range batches after verifying archive offsets
and bounding intervening bytes. Bulk original-frame member payloads
are 15.41 GB compressed or 25.20 GB unpacked across the proposed
shards, with an 8.00 GB peak original-member shard bound. Converted
storage and total transfer wall time still need estimates from approved
shard runs.

The earlier staging list was reviewed; its stale staging.tmp entry is
excluded. Raw, converted, author helper and image artifacts stay outside
Git. Nothing was staged or pushed.
