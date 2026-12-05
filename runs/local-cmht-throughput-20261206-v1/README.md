# Persistent CMHT single-frame throughput benchmark

Both fresh benchmark processes exited 0, completing 16 frames each in
the same approved order, four passes of dusk/90, night_0/0, night_1/0,
night_2/326. No other frame, inference or GPU variant was run. Each
variant loaded one checkpoint into one resident model. The benchmark
passes an immutable, per-call radar policy to the existing overlay
forward. The event-disabled fusion remains bound throughout. No
mode, model parameters, thresholds, sensor transforms or upstream
source files were modified. See [exact commands](execute.log) and
[implementation diff](implementation.diff).

All 32 calls passed finite shape checks, exact ordered classes and
rtol=1e-5/atol=1e-6 against the corresponding independent smoke
artifact. Parameter and buffer digests matched the verified
checkpoint before and after both variants. Per-frame file-input
hashes, access guards and module traces verified the event was absent,
the three camera slots were retained, and the radar flag switched
without leakage. Zero event feature slices and zero night radar
fusion halves were checked every frame. Serialized output arrays
were rehashed. The frame journals reference the private digests and
record exact equality and maximum absolute error for each tensor.

The [measurement summary](summary.json) separates the first pass
from the remaining 12 frames. Each measured forward is CUDA
synchronized. CPU input preparation, blocking queue wait, host-to-device,
model forward, and output comparison/serialization were recorded
separately. Whole-process time also includes Python imports, checkpoint
verification/loading, and final state digest. CPU utilization uses
100% per logical CPU core. GPU and memory activity samples are
device-wide, requested at 100 ms, and may share underlying driver
averaging windows.

| Measure | No prefetch | Depth two |
|---|---:|---:|
| Whole process, seconds | 30.51 | 26.57 |
| End-to-end frames/s including startup | 0.524 | 0.602 |
| Initialization including load/verification, seconds | 10.773 | 8.954 |
| First pass, seconds | 1.216 | 0.884 |
| Steady window, seconds | 2.020 | 1.913 |
| Steady frames/s | 5.940 | 6.274 |
| Mean input preparation, ms | 48.94 | 91.65 |
| Mean blocking queue wait, ms | 0 | 0.008 |
| Mean transfer, ms | 2.52 | 4.97 |
| Mean synchronized forward, ms | 113.84 | 150.95 |
| Mean validate/serialize, ms | 2.55 | 2.99 |
| Whole-process CPU utilization | 86% | 101% |
| Steady CPU utilization | 107.5% | 127.4% |
| Peak process RSS, KiB | 8436744 | 9423724 |
| Peak allocated/reserved PyTorch VRAM, MiB | 741/824 | 741/824 |
| Steady device VRAM peak, MiB | 5038 | 5019 |

Depth two increased observed steady throughput by 5.61% and
whole-process throughput by 14.83%. Startup ran faster in the second
process, so the latter difference is not attributable to prefetch
alone. CPU preparation and forward both took longer during depth two,
while overlap reduced time on the critical path.

| Steady GPU samples | Count | Mean | Median | p95 | Peak | ≥80% |
|---|---:|---:|---:|---:|---:|---:|
| No prefetch compute | 20 | 51.0% | 50.5% | 59.0% | 59% | 0% |
| Depth-two compute | 19 | 51.7% | 51% | 57% | 57% | 0% |
| No prefetch memory activity | 20 | 20.6% | 21% | 24% | 24% | — |
| Depth-two memory activity | 19 | 20.9% | 21% | 24% | 24% | — |

Active transfer/forward window compute averaged 51.2% (14 samples)
and 51.7% (19 samples). Peak sampled total VRAM over both full
processes was 5,038 MiB. The approximately two-second steady windows
on repeated cached samples do not establish reliable sustained
utilization. The 80% objective was not observed in those windows.

## Production planning

Recommend a single persistent model, frame-local suppression flags
and a bounded depth-two CPU prefetch queue, with no-prefetch as the
reference and fallback when RAM is constrained. Keep serial FP32
single-frame execution. Depth two used about 0.94 GiB more host RSS.
Verify representative on-disk input/preprocessing and output stages
in a longer, independently approved measurement with balanced
variant order before treating the small observed gain as general.
Do not raise batch size to pursue utilization.

For planning only, use 4–6 effective frame-forwards/s. Six is near
the audited steady rate; four is a planning allowance for less
favorable I/O and preprocessing. These rates already include local
input preparation, transfer, forward, validation and serialized output.
Add 10.8 s per initialization and then 20% contingency. This excludes
bulk input acquisition, future event-grid generation, evaluator work,
and training. Source files and adapted checkpoints may differ from
the target smoke cache.

| Inference workload | Modeled initializations | Estimated elapsed |
|---|---:|---:|
| 1,056 source forwards | 3 | 4.2–5.9 min |
| 8,996 frozen target forwards | 1 | 30.2–45.2 min |
| 17,992 held-out adapted forwards | 8 | 61.7–91.7 min |

Common region and annotation support, yaw-only primary representation
and tilt sensitivity, class and difficulty contract, dusk Doppler
interpretation and the 100-frame bootstrap with 50/200 sensitivity
remain open. No acquisition, study AP, training, or further inference
was performed.
