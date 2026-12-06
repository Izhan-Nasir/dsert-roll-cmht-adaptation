# Adapted held-out inference completed and sealed

All eight fixed update-256 checkpoints passed preflight, including
method, original weights, selected parameter names/counts, training
rosters, restoration and frozen-state digests. The immutable M3 seal
and all 32 production training checkpoints were reverified. Each
A3 and A4 model ran only on its own held-out drive. Every drive's
exact frozen eligible roster was matched, including the 17 original
exclusions. The private prediction seal covers 18 verified shards,
17,992 adapted predictions and the public summary digest.

Private seal: ~/dsert-build/private-M4-heldout-20261206-v1/prediction-seal.json.
SHA-256: e2cccce3046584fa277084aa069f6924bfd2ded1957d7e1273e6712e43a9f1d3.
Full predictions remain private. Per-frame receipts bind original
IDs, sensor and label seals, frozen reference and adapted checkpoint.
Artifacts retain original GT geometry, full rotation, original
pre-voxelization point counts from the identical verified frozen
inputs, and mapped names. Original class metadata and calibration
remain bound to the immutable source label and input shard receipt.

| Drive | Predictions per method | A3 wall | A4 wall | A3/A4 proposal boxes outside tolerance |
|---|---:|---:|---:|---:|
| Dusk | 3377 | 9m41s | 10m50s | 117 / 133 |
| Night rain 0 | 3108 | 8m24s | 9m44s | 150 / 148 |
| Night rain 1 | 1864 | 4m54s | 5m53s | 45 / 56 |
| Night rain 2 | 647 | 1m49s | 2m06s | 14 / 19 |

The independent native proposal paths agreed on every proposal
count, ordered class and top-100 eligible per-GT match. All proposal
scores passed numerical tolerance. There were 682 frames with at
least one ordered proposal-box element outside rtol 1e-5 and atol
1e-6. Worst absolute box-element difference was 0.0001358985901.
Relative differences over nonzero reference values, also recorded,
can become large near zero. These are strict numerical failures,
with no observed material change to proposal counts, ordered classes
or per-GT recall. Native nondeterminism was independently diagnosed
earlier on frame 76; this run does not localize each target mismatch.
No tolerance was relaxed, and all scored inputs will be the actual
adapted outputs.

Exact-zero event gating passed on every exposure, with the event
encoder skipped. Night radar modules and sparse/dense contributions
passed suppression, and dusk retained radar. A4 effective matrices
matched one application of the restored factors. Model state was
checked after every shard. All eight processes exited 0 and no
retry was needed.

Combined model process wall time was 3,201.95 seconds. Peak total
device memory was 9,937 MiB, peak WSL process RSS 8,669,992 KiB and
WSL swap peak 99,380 KiB. Peak PyTorch allocated was 2,272,081,920 B
and reserved 13,925,089,280 B as separately reported by the WSL
runtime. Allocator reserved and device telemetry are different
measurements. Steady GPU compute averaged 59.30% over 2,923 samples,
with a device temperature peak of 59 °C.

The next gate is a five-minute CPU timing run on the sealed adapted
artifacts. The full paired recovery evaluation remains subject to
separate approval. No study AP, statistical run, training, repeat
M3 inference or publishing occurred.
