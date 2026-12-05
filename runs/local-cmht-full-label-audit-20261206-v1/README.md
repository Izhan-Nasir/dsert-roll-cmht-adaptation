# Full frozen CMHT annotation audit

The approved label-only extraction passed. It issued the reviewed
20 contiguous zero-gap ranges with no index reread and no unrelated
sensor payload. Verified exact 206 ranges, names, sizes and payload
CRCs, and wrote private SHA-256 journals. The reporting pass rehashed
every file against those journals. The [range receipt](range-receipt.json)
records the 20 start/end offsets, verified member counts, journal
digests and original exclusions. All 8,996 eligible annotations were
extracted as original JSON files; the 17 exclusions were untouched.

Network bodies: 8,623,327 prior index bytes plus 3,691,619 label-range
bytes equals 12,314,946 cumulative, with 0 gap bytes. The latter
contains 2,659,144 useful compressed label bytes and 1,032,475 ZIP
member overhead bytes. The combined private index, plan, annotation
files and journals occupied 51,789,824 allocated bytes. The authorized
extraction and prepared audit took 27.72 s (peak RSS 88,844 KiB);
the pooled report and second verification took 3.48 s (peak RSS
100,740 KiB). Both exited 0. No model forward ran.

The [annotation statistics](annotation-statistics.json) report per-drive
and pooled results. Tilt is max(abs(roll), abs(pitch)) > 1e-6 radians.
The primary geometric statistic is the maximum Euclidean displacement
between corresponding corners of one original full-orientation cuboid
and its yaw-only version. The statistics distinguish per-box maxima,
pooled corner distances, and tilted-only maxima. Quantiles are minimum,
median, p95, p99 and maximum. Angles are in radians for roll/pitch and
signed degrees for azimuth. Region rule counts are nonexclusive; the
union avoids counting behind-axis annotations twice.

| Drive | Frames | Annotations | Vehicle | In region | Empty in-region Vehicle GT |
|---|---:|---:|---:|---:|---:|
| dusk_clear_0 | 3377 | 5230 | 5187 | 1694 | 1993 |
| night_rain_0 | 3108 | 5497 | 5087 | 2892 | 1284 |
| night_rain_1 | 1864 | 6285 | 6015 | 1542 | 767 |
| night_rain_2 | 647 | 1873 | 1873 | 520 | 291 |
| Total | 8996 | 18885 | 18162 | 6648 | 4335 |

See [scientific proposals and the next benchmark approval](decisions-for-review.md).
The exact command and process resources are in execute.log,
combined-resources.log, and report-resources.log. Raw files and
individual SHA-256 journals remain outside Git.
