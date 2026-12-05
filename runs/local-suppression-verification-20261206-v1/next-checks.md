# Proposed next checks

## CMHT conversion and geometry

Proceed only after separate scope approval. Start with the pinned four
drive identities, approved 8,996 eligible IDs and 17 exclusions. Check
timestamps and frame-to-file joins, preserve original labels and
roll/pitch, and verify coordinate conventions with synthetic box/camera
round trips plus source and target BEV/camera overlays. Quantify tilt
and yaw-only corner displacement across eligible Vehicle labels. Keep
the audited split and approved policy of event-only suppression for
dusk and event-plus-radar suppression for the three night drives,
with matched SER source control. Verify calibration and radar timing
independently before any target detector run.

## Throughput study after scientific checks

Freeze a reference with per-stage timing for I/O, CPU transforms and
collation, device transfer, and synchronized forward. Separate cold
start and steady-state timing. Then test in order: bounded prefetch of
verified local input files; profiling and worker parallelism for the
same CPU transforms; keeping the evaluated checkpoint resident across
frames; and pinned CPU buffers plus overlapped nonblocking transfers
on a separate CUDA stream with explicit stream dependencies. Compare
input digests, ordered predictions and tolerances against the
reference at each change. Keep batch size and precision fixed, measure
GPU utilization, VRAM and host RAM, and retain a test without any of
the optimizations. The smoke timings and global utilization samples
are infrastructure observations rather than throughput benchmarks.
