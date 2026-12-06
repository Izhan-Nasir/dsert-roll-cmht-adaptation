# M3 frozen inference stopped at proposal equivalence

Contract v1, checkpoint SHA-256, original detector revision, 1,320
checkpoint state entries, 121,712,405 parameters, eleven input shard
receipts and exact frame counts were verified. The first launch hit a
local Python name-resolution error before any detector forward. After
correction, S5 sealed two independent prediction shard receipts for
all 352 source frames, and SE verified 15 frames. The first failure
was SE on source sequence Clear/2025_04_01_16_11_05 frame 76. The
approved bounded diagnostic used depth zero on only that unverified
frame. At the same ordered ROI element (0,6,1), S5 was 0.21630859375
and the SE retry was 0.21630096435546875. The 7.62939453125e-6
absolute difference exceeded the 3.1630859375e-6 allowance implied
by rtol 1e-5 and atol 1e-6. The maximum absolute and relative
difference in the original failed comparison were 7.6293945e-6
and 3.527088e-5. No tolerance or proposal ordering changed.
The cause remains unverified. Both exceptions and the diagnostic
tensor digest are preserved.

The 367 accepted frame artifacts were rehashed. All final and
proposal outputs, GT and pre-voxelization per-GT LiDAR counts remain
private. Source counts use the released yaw representation, target
code uses original full rotation, and point counts originate from
the raw LiDAR arrays before the synthetic sentinel is appended.
SER and CMHT remain pending. The 9,685 pending frames include the
unverified SE frame 76. There are no study point estimates.

S5 completed in 88.72 s wall time with 8,509,692 KiB peak process RSS
and observed 4,125,097,984 B peak PyTorch reserved device memory.
The combined source production segment had 464 total GPU samples
and 27.1% mean utilization including startup/idle. Peak total device
memory was 7,986 MiB. The short interrupted source run does not
establish a representative full-population GPU-utilization result.
All observed invocations used about 158.02 seconds of the 69-minute
ceiling.

The native Waymo CPU scoring fixtures passed for synthetic perfect,
empty and no-GT cases. The production evaluator and top-100 proposal
recall stay gated on complete sealed prediction artifacts. The
bootstrap sampler and bounded evaluator timing script are prepared.
No statistical run or companion tilt matcher comparison took place.
Neutral target example IDs were fixed independently, and private
diagnostic rendering is prepared for the completed prediction set.
The adaptation parameter implementation and later feasibility
protocol remain unexecuted.

Proposed next approval is a three-minute diagnostic for only source
frame 76 with stage-level proposal trace points. Compare raw LiDAR
and radar inputs and their voxelized tensors, then compare raw dense
head outputs, proposal decoding and NMS separately with unchanged
FP32 and tolerances. First inspect whether available receipts suffice.
If necessary, use at most two separately labelled diagnostic forwards
on this frame only. Keep the sealed S5 artifact intact. Bring any
proposed numerical execution change back for approval. Adaptation
remains gated on a complete degradation record with uncertainty.
