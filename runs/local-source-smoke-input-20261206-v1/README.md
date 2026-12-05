# Local source smoke input, frame 67

The research and detector Git revisions and pre-download WSL and physical
D: free space are in [preflight.log](preflight.log). The active editable
detector is /home/khanh/dsert-build/detector-v2-source at
158d3e1dce94ce804405ffbc2291351231431541. Its accepted archive was
left in place. The legacy environment was reused without changes.
The private acquisition directory occupies 1,427,579,230 apparent bytes
at the storage receipt. No pilot sensor data beyond frame 67 was fetched.

- [Manifest recovery](manifest.log) reran source_plan's original selection
  and serialization against pinned API directory metadata. It produced
  the original 125,544 bytes, digest, 352 frames, and 22 sequences. The
  optional four-byte sensor-object probe was suppressed, and functions
  unrelated to the authorized intake were left unused. The unused FRDR
  HTML-parser import was omitted from the local execution.
- [Frame receipt](frame.log) verifies all six exact files and the
  pinned validation split and contiguous 67–82 selection. The six files
  total 7,572,607 bytes. Downloads were streamed with bounded byte counts
  and atomic promotion after size and digest verification.
- [Preprocessor command](preprocess.log) used the local pinned blob,
  left data and one worker. The [event grid receipt](event-grid.json)
  matches the original array digest and compressed size.
- [Checkpoint receipt](checkpoint.log) verifies the pinned model
  revision 04115e7b5a81a006b713c916309034ee2000c959 and the local
  1,418,450,503-byte artifact. Acquisition and CPU input preparation
  did not deserialize the checkpoint.
- [Input preparation](input-shapes-and-digests.json) used the original
  DSERT dataset, full sequence annotation, transforms, data processor
  and collator. It selected exactly one annotation by original sample ID
  and all five filenames. The dataset happened to place it at index 67
  of 100. All camera intrinsics and extrinsics matched the sequence
  calibration before CUDA transfer. The LiDAR and radar counts in the
  receipt are processed counts and include upstream sentinel handling.

## Proposed first forward

Run from the research repository after approval, using a new private
output directory:

```bash
timeout --kill-after=10s 290 bash runs/local-source-smoke-input-20261206-v1/run-smoke.sh \
  --mode forward --output "$HOME/dsert-build/private-source-smoke-20261206-v1/forward-v1"
```

The launcher rechecks input receipts, checkpoint size and SHA-256, and
the original released config and base config. It builds the model on
CPU and records checkpoint top-level keys, epoch, optimizer-state
presence, and exact name/shape coverage by component before GPU
execution. It names matched, missing, unexpected and shape-incompatible
state entries. Missing inference weights or buffers and shape mismatches
block the forward. Only absent BN counters or lidar.global_step are
permitted bookkeeping omissions. The load uses the same exact name and
shape merge as the upstream evaluation loader, with an added coverage
gate. No prefix rewriting or threshold tuning is applied.

Use batch one, the five released inputs, eval mode, no gradients or
autocast, and disable TF32 for FP32 arithmetic. The original camera
fusion and gate execute unchanged. A read-only ROI-head hook records
upstream first-stage proposals before final postprocessing. Require
finite final boxes, probabilities and class IDs and finite ROIs, scores
and labels, with aligned shapes. The upstream proposal scores may be
raw scores, so only the final confidences are checked against [0,1].
An empty final prediction can pass. Save results privately with
synchronized timing and CUDA allocated/reserved memory.

Propose a five-minute ceiling inclusive of kill grace, approximately
6–10 GiB available host RAM for CPU load/build, and the 10 GiB RTX 3080
with available VRAM rechecked at launch. The measured free VRAM at
preparation was 7,559 MiB, and real-forward peak is unmeasured. On OOM
or coverage failure, preserve the first error and stop for review.

## Future default-overlay parity

The unmodified detector forward will produce the baseline. After a
separately reviewed default-disabled overlay exists, repeat the same
launcher contract using that implementation and an independently
written private result directory. Compare identical config, input and
calibration digests, checkpoint coverage, and precision settings. The
[comparison script](compare-default-overlay.py) then compares ordered
first-stage and final outputs, exact classes and shapes, and floating
values at rtol=1e-5 and atol=1e-6. The comparison awaits real baseline
and overlay outputs. No overlay was implemented during preparation.
