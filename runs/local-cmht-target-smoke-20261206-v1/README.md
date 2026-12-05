# First CMHT target-frame detector smoke tests

Four separately launched FP32 single-frame forwards passed in an overall
99 seconds. All named frames were checked against the frozen manifests.
No new acquisition or threshold, calibration, feature-scale, ground-height
or mount-pitch change was made. Masks and annotation classes are from
the original converted samples. The proposed region is descriptive only.

| Drive/frame | LiDAR input rows | Radar input rows | Raw GT / Vehicle in proposed region | Proposals / final |
|---|---:|---:|---:|---:|
| dusk_clear_0/90 | 28765 | 964 | 3 / 3 | 23 / 23 |
| night_rain_0/0 | 27469 | 0 | 4 / 2 | 20 / 20 |
| night_rain_1/0 | 27829 | 0 | 3 / 1 | 18 / 16 |
| night_rain_2/326 | 29667 | 0 | 1 / 1 | 12 / 11 |

All GT classes in these frames map to Vehicle. All final detections were Vehicle. The night_rain_1 and night_rain_2 proposal sets also contained class-ID 2 proposals that the released postprocessor did not retain. All proposals
and detections passed finite checks, with positive dimensions for
nonpadding boxes. RGB and thermal batches were 1x3x320x480 and
1x3x512x640 respectively. Float64 CPU point and calibration arrays
followed the original float32 GPU transfer. Feature orders were
batch,x,y,z,intensity and batch,x,y,z,doppler. The raw dusk radar
contained 982 points. Dataset filtering and the upstream retained-radar
sentinel yielded 964 rows; the raw radar XYZ and vr values match the
converted arrays exactly at float32 precision. The loader's composed
dusk transform is identity. Doppler equivalence remains unverified.

All four event traces showed no event file read, encoder, projection
or attention call; exact event zero slots were measured before and
after the gate. The three night traces showed no radar file reads,
radar CPU processing or radar backbone calls. The dense radar slice
and five sparse radar slices were exactly zero, with zero radar sites
and zero radar input rows. All 1,320 state entries matched the pinned
checkpoint, and the 121,712,405-parameter model had identical pre-
and post-forward state digests, also matching the verified source state.

The private overlays use green ground truth, orange proposals and
magenta final detections. Several road-object boxes appear plausible,
including visible vehicles at dusk and the left-side vehicle in
night_rain_2. Some RGB/thermal projections clip at image borders;
night_rain_2 shows the expected thermal clipping. Large near-camera
projected boxes appear in dusk, night_rain_1 and night_rain_2 and
correspond to near-origin boxes visible in BEV. The overlays do not
establish detector accuracy, physical calibration, or threshold changes.
The visualization helper initially imported edge/dimension constants
from the wrong module. Correcting that import generated the overlays
without any repeat inference. Only hashes and visibility counts are
in the [private artifact receipt](private-overlay-receipts.json).

RAM available at launch was 16.06 GB and GPU free memory was 7,398 MiB.
Peak process RSS was about 8.04 GiB. Samples at 150 ms were device-wide,
including host graphics and process initialization. Peak activity was
92% compute and 72% memory, with peak 5,042 MiB total device memory use.
Peak PyTorch allocated and reserved bytes across the four cases were
695,739,904 and 855,638,016. See [summary](summary.json) and the
per-drive inputs/verification, coverage, fusion, resources and config
records for full counts, timings and SHA-256 values.

No AP was computed. See [the proposed annotation and scientific next
steps](next-audits.md). The staging proposal is review-only and excludes
private and transient artifacts.
