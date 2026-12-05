# Proposed next bounded label audit

## Acquisition and analysis

Use the private recommended-label-plan.json from the verified index gate.
It selects 20 contiguous ranges (dusk 2, night 0 14, night 1 3,
night 2 1) with zero gaps and a maximum body of 1,048,288 bytes.
It excludes all 17 missing-thermal labels. The future extractor
recomputes the range plan from the private index and frozen manifest
before networking, enforces the reviewed response-body budget, checks
HTTP 206, range, local name/encoding, CRC and unpacked size, and
writes only approved JSONs plus SHA-256 receipts. No bytes from
unrelated archive members are planned.

Request 16 MB cumulative HTTP body authorization including the
8,623,327 bytes already read, 64 MB of private working storage for
indexes, labels and journals, two concurrent requests, and two minutes
inclusive of a ten-second termination grace. Planned cumulative bodies
are exactly 12,314,946 bytes. One redirect plus one 206 per range would
be about 40 HTTP transactions. Estimated extraction wall time at
observed index response latencies with two workers is 15–40 seconds,
with MacDrive and small-file writes variable. Do not retry a failed
transaction automatically.

Proposed commands after approval, from the repository:

```bash
source runs/local-detector-build-v2/environment.sh
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
index="$HOME/dsert-build/private-cmht-index-20261206-v1"
labels="$HOME/dsert-build/private-cmht-label-audit-v1"
timeout --kill-after=10s 90 "$LEGACY_ENV/bin/python" scripts/cmht_label_extract.py \
  "$index/recommended-label-plan.json" "$index" "$labels" --approved-body-cap 16000000
timeout 20 "$LEGACY_ENV/bin/python" scripts/cmht_label_orientation_audit.py \
  "$HOME/dsert-build/private-cmht-geometry-20261206-v1" "$labels" "$labels/audit.json"
```

The offline audit checks the existing CRC/size receipts again, keeps
original JSON rotations intact, and reports original classes, eligible
vehicles, nonexclusive per-rule removals and their union, in-region
counts, empty in-region Vehicle-GT frames, range/azimuth, tilt rates,
RPY distributions, and per-box maxima and pooled corner displacement
at median, p95, p99 and max. Count removal rules independently so
overlapping exclusions can be reconciled with the union.

## Scientific proposals

1. **Tilt.** The 12-frame check found two tilted cuboids and a 0.2737 m
   yaw-only displacement maximum. Keep every original rotation and
   report per-drive and in-region distributions. Recommend considering
   yaw-only Waymo as the common primary representation only after
   reviewing prevalence and displacement with sensitivities defined in
   advance. Compare with a full-orientation diagnostic or a declared
   stratification if the mismatch is material. Do not apply exclusions
   or a cutoff based on the twelve samples.
2. **Annotation support.** Keep the ±35-degree and 70 m inclusive mask
   provisional and symmetric for predictions and GT. The label audit
   measures spatial coverage and empty-GT counts, while occlusion,
   completeness and differing RGB/thermal visibility require an
   independent audit. Keep the approved frame set unchanged.
3. **Doppler.** The CMHT released dusk PCD contains vr and its converted
   float32 values match the release. The pinned DSERT loader consumes
   doppler without a sign/unit conversion. Datatype and field names
   establish neither equivalence nor approach/recede sign. Keep dusk
   as released and night radar disabled. Validate publisher exporter
   definitions or measured signed radial motion with defensible
   timing before any scientific equivalence claim or correction.
4. **Night timing.** Night extracted indices and READMEs show absent
   usable timestamps. The dusk 100-tick median is consistent with
   nominal 10 Hz and millisecond ticks but does not prove the tick unit.
   Investigate original publisher clock metadata or an exact bag-to-ID
   join only under separate approval. Do not adopt rewritten MCAP
   timestamps.
5. **Bootstrap.** If original night timing cannot be recovered, propose
   100 eligible frames per contiguous block in original-ID order within
   each drive, with 50/200-frame sensitivity. Split at documented
   recording discontinuities, preserve known gaps and exclusions and
   disclose how blocks span missing IDs. Pair the same draws across
   frozen and adapted outputs and assign distinct evaluator IDs to
   repeated frames. These blocks represent frame counts. No change to
   the time-block contract is approved.
6. **Common difficulty/classes.** Retain the proposed Vehicle mapping
   (Car, Truck, Van, Bus, LongVehicle), original classes, the separate
   Pedestrian mapping and the unchanged Bike output. Use one common
   eligible population with evaluation-copy raw difficulty zero
   (Waymo Level 1), preserve original difficulty and measured density,
   and avoid additional points-per-box or visibility filtering unless
   separately approved. Zero eligible GT remains unestimable. Positive
   GT with no prediction is AP zero under the verified synthetic
   contract. No scientific scoring treatment is finalized.

## Persistent benchmark

Prepared scripts/cmht_persistent_benchmark.py with a dry-plan default.
Compare fresh processes with queue depth 0 versus one CPU producer and
depth 2, reusing only the four acquired smoke frames. Keep a single
resident model for each fixed modality profile (dusk and night, loaded
serially) and one frame per forward. Collect cold start separately,
compare ordered output arrays against the archived target baseline at
existing tolerances, and check the exact checkpoint digest before and
after each profile. Future approved runs should capture GPU compute,
memory and VRAM at 150 ms and report active-window versus whole-process
utilization, measured throughput, host RAM and per-stage timings.
Aim above 80% sustained compute where feasible without changing batch
size or model behavior. Repeat count and wall ceiling need separate
approval. No benchmark forwards have run.
