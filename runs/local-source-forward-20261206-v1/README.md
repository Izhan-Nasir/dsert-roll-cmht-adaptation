# First local source-frame FP32 forward

One approved detector call ran on original Clear/2025_04_15_08_25_27
frame 67 using the active compiled checkout at
158d3e1dce94ce804405ffbc2291351231431541. The launcher used the pinned
config and thresholds, upstream batch construction and calibration, and
all five modalities. It ran in evaluation mode with no gradients,
autocast or TF32. The calibrated point and camera tensors were finite.
The original data transfer performs the FP32 casts. One ground-truth
annotation remained after input processing.

The coverage gate verified the pinned checkpoint SHA-256 before
deserialization. All 1,320 state entries matched, covering a model with
121,712,405 parameters. There were no missing, unexpected or
shape-incompatible entries. The optimizer state was present in the
serialized checkpoint and was not installed or used. See the
[coverage by component](checkpoint-coverage.json) and [resolved config](resolved-config.yaml).

Three valid first-stage proposals and three final Vehicle predictions
passed shape and finite-value checks. No AP was computed. The synchronized
forward took 0.740070 seconds. The process exited 0 in 25.80 seconds.
Per-detection details and the actual arrays remain outside Git.
The [artifact checksum and validation](artifact-check.txt) were verified
by reopening the saved NPZ with pickle disabled.

Before launch WSL had 16,109,563,904 available RAM bytes, with GPU memory
reported at 2,714 MiB used and 7,340 MiB free by nvidia-smi. The process
peak RSS was 8,477,384 KiB. The highest sampled total GPU use was 5,050
MiB, including other users of the device. PyTorch measured 700,635,648
allocated bytes and 828,375,040 reserved bytes at peak during the
forward. See [baseline](baseline.log), [resource samples](resources.csv),
[process resources](process-resources.log), and [run log](forward.log).

The execution wrapper logged the exact approved command. Instrumentation
added state component grouping, input receipts, memory and artifact
checks outside upstream source. No running thresholds or model
configuration were changed. Default-overlay parity awaits a separately
approved overlay and independent run.
