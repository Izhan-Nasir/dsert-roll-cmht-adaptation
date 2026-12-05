# Local default-overlay parity, source frame 67

PASS at the original rtol=1e-5 and atol=1e-6. Comparisons used the
full-precision private arrays. The [saved baseline versus repeat](baseline-repeatability.json),
[fresh baseline versus overlay](parity.json), and
[saved baseline versus overlay](saved-baseline-vs-overlay.json) all
passed. Ordered label IDs were exact. Floating tensors were within
tolerance, with exact equality reported separately for each tensor.
Both fresh runs produced three proposals and three Vehicle detections.

The [external overlay](../../overlays/dsert.py) has two explicit
false defaults and delegates directly to the released factory. Enabling
either flag raises until the intervention is separately approved.
The upstream source diff was empty apart from the two previously
generated version files. See [exact overlay diff](overlay.diff).

The fresh processes used seed 1024 for Python, NumPy and PyTorch,
PYTHONHASHSEED=1024, and the existing CUDA/cuDNN determinism settings.
FP32, eval mode, no grad, and disabled TF32 and autocast were held
constant. The deterministic-algorithms and cuDNN deterministic flags
were false in both processes. The comparison establishes numerical
repeatability within tolerance on this stack. The exact state digests
for all 1,320 entries matched before and after both forwards.
All three camera modules and the radar backbone executed in both.
The active x_conv3 fusion ran once. Density-query fusion was inactive.
Read-only hashes identified the proposal head as the earliest measured
component with a nonidentical tensor digest. Its proposal values and the
downstream final outputs satisfied the prespecified tolerances.

The first baseline attempt stopped at an audit-hook KeyError. The
hook initially looked for generic batch predictions. The actual
CenterHead with second stage enabled exposes rois, roi_scores, and
roi_labels. The corrected audit was rerun in new output directories
within the authorized budget. No model, input or threshold was changed.
See [initial traceback](baseline.log) and [corrected commands](execute-corrected.log).

Corrected subprocess elapsed times: 21.77 s baseline and 24.17 s
overlay (72.69 s including the failed audit attempt). Synchronized
observed forwards including intermediate fingerprints took 0.449 s
and 0.460 s. Peak RSS was 8,469,164 KiB and 8,483,688 KiB respectively.
Each had 700,635,648 peak allocated and 828,375,040 peak reserved
PyTorch CUDA bytes. The GPU total peaked at 5,094 MiB in sampled
system-wide measurements. Launch availability was about 15 GiB RAM
and 7,573 MiB of GPU memory for the corrected run.

Full-precision outputs remain in private local directories. The
[baseline receipt](baseline-summary.json) and [overlay receipt](overlay-summary.json)
hold hashes and shapes. Configurations, state coverage, input digests,
audit traces, commands and resource samples are small project evidence.

[Suppression checks proposed for separate approval](suppression-plan.md).
[Milestone staging candidates](milestone-staging.txt) are a review list.
No files were staged and no commit or push was performed.
