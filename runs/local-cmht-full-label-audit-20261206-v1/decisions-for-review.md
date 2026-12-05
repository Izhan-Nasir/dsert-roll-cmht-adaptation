# Decisions for scientific review

## Tilt and common scoring region

The full eligible audit found 965/18,162 tilted Vehicle boxes (5.31%),
including 252/6,648 in the provisional region (3.79%). Dusk has the
largest in-region rate at 9.03%; night_rain_1 has the largest full-label
rate at 10.24%. The overall in-region per-box maximum corner displacement
has p95 0 m, p99 0.0822 m and maximum 0.2700 m. Among tilted in-region
boxes alone the median is 0.0431 m and p95 0.1872 m. The tails warrant
a sensitivity analysis even though most box orientations are level.

Recommend retaining yaw-only Waymo as the candidate primary common
representation with every original rotation preserved. Before scoring,
predeclare displacement strata and a paired full-orientation or matched
sensitivity check with explicit denominators. Do not silently omit
tilted boxes or choose a displacement cutoff after examining scores.
The label audit measures geometric displacement, not its effect on
matching/AP, image visibility, or calibration quality.

Keep the proposed symmetric inclusive ±35-degree, 70 m mask. It retains
6,648 of 18,162 mapped Vehicles and leaves 4,335 frames with no in-region
Vehicle GT. Retention differs by drive (25.64% to 56.85%). The radius
rule excludes zero observed Vehicle labels; this does not establish
label support up to 70 m, since the maximum labeled Vehicle range is
57.19 m. The measured distribution is not evidence of completeness,
especially in clipped, occluded, or poorly illuminated regions.
Keep every eligible frame and review annotation support independently.

## Class, difficulty, timing and radar

- Preserve original classes and map Car, Truck, Van, Bus, and LongVehicle
  to Vehicle. Keep Pedestrian separate and the Bike output head unchanged.
  BicycleRider and other original labels remain in the audit. Their
  treatment outside Vehicle analysis must be declared explicitly.
- Recommend keeping the proposed common Waymo Level-1 policy:
  evaluation copies use raw difficulty zero for all eligible Vehicles,
  with no extra points-per-box cutoff. Preserve original difficulty or
  its absence and record point density where available. Empty eligible
  GT remains unestimable and positive GT with no predictions remains zero
  under the verified synthetic contract. Neither setting is finalized
  by this label audit.
- Labels contain no authority for night timing. Seek publisher timing or
  a verified bag-to-frame join before assuming time blocks. If impossible,
  propose paired contiguous **100-frame** blocks in original frame-ID
  order, with **50- and 200-frame** sensitivity, split at verified
  recording boundaries. Disclose missing IDs and use distinct evaluator
  IDs for replicated frames; pair all resamples across matched source
  controls and target predictions within each scope. These are not
  verified ten-second blocks. Obtain approval for changing the contract.
- Dusk Doppler sign and unit equivalence remains unverified. Preserve
  radar as released for dusk, and radar suppression for all three nights.
  An exporter specification or independently timed radial-motion
  check is needed; labels cannot resolve the convention.

## Next benchmark approval

Request one bounded benchmark only, with two fresh serial variants:
persistent model with no prefetch, then persistent model with one
CPU producer and depth-two prefetch. Use the four already acquired
approved target samples and four passes per variant (32 single-frame
forwards total). Keep one fixed-modality model resident at a time:
one dusk profile, one night profile. Existing smoke outputs provide
the reference. Exclude the first pass within each profile when computing
steady-state throughput; retain cold-start and full end-to-end results.

Use a **five-minute combined ceiling**, recheck available RAM and VRAM,
suggest roughly 10 GiB host RAM and 6 GiB free GPU memory based on the
prior smoke runs, and sample device compute/memory/VRAM at 150 ms.
Report active-window and whole-process utilization separately, with
sustained compute above 80% as an objective, subject to measured
bottlenecks and output equivalence. Preserve one frame per forward,
FP32, no gradients/autocast/TF32, the pinned config and thresholds,
suppression flags, exact frozen state digests, exact ordered class IDs
and existing tolerances (rtol=1e-5/atol=1e-6). Future async transfer
experiments remain separate. Neither benchmark variant has run.
