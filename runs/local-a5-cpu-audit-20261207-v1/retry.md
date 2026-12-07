# Phase-aware A5 retry

Nine CPU fixtures passed. A5 records per-exposure file access, camera and
radar calls, ROI entry, fusion entry and gate observations. It requires ROI
and gate absence on intentional dense-only exposures. The A3/A4 checker
remains unchanged. The single retry completed eight updates and 41
forwards with initial checkpoint prediction parity and fresh-process
restoration. Four dense-only and four joint updates passed finite-gradient,
frozen-state and modality checks. Absolute frozen hashes were checked
inside the runner and were not exported. Phase II had valid ROI on all
16 exposures. No naturally empty proposal episode occurred. The
fallback checker passed CPU tests and remains unexercised on this GPU run.

Mean heatmap and localization losses were 0.36243 and 3.35925 in Phase I,
and 0.31517 and 3.00073 in Phase II. Mean ROI classification, regression
and corner terms were 0.09861, 0.19775 and 0.20060. Maximum selected
weight-change norm was 0.05217 in Phase I. In Phase II the largest ROI
weight-change norm was 0.02419. Per-parameter norms and changes are in
the update receipts.

Proposal recall at 0.25, 0.50 and 0.70 moved from 5/5, 3/5, 0/5 to
5/5, 3/5, 1/5. Mean best proposal IoU rose by 0.00839. Final matches fell
from four to three. Per-GT proposal IoU and ordered matched detection IoU
are in retry-quality.json. Unmatched GT has no matched detection IoU.
Box-element error decompositions were not captured. The diagnostic
completed successfully and the descriptive quality flag was false.
These are three training frames.

Mean synchronized forward/backward milliseconds per exposure were
73.64/4.47 and 154.46/7.10 for Phase I and II. Optimizer steps averaged
4.41 and 7.27 ms respectively. Timed GPU segments sum to about 0.32 and
0.65 seconds per update, excluding loading and repeated frozen-state
hashing. Combined wall time including restoration was 63.43 seconds.
Standalone restoration duration was not instrumented. Peak PyTorch
allocated/reserved were 2,774,056,448/4,026,531,840 bytes, sampled device
use peaked at 7,276 MiB, and host RSS reached 8,462,064 KiB.

## Proposed next learning gate

Request five minutes for up to 32 updates and 146 forwards including
18 evaluation forwards. Use fresh weights and the same four-exposure
FP32 recipe. Allocate 16 dense-only and 16 joint updates. Fix nine frames
before training, three per training drive. Use the median frame by
original eligible ID within three predeclared annotation strata per
drive: no eligible GT, nearest eligible GT under 20 m, and nearest
eligible GT at least 20 m. Check and report density strata within the
selection and radar policy. Stop preparation for review if a stratum is
absent. Measure per-GT best proposal and final IoUs, precision errors,
heatmap and localization terms, proposal recall and training-set AP.
Reserve about 16 seconds for timed training segments using the retry
rates, with startup, frozen-state hashing, data loading, checkpoints,
evaluation and contingency priced under the five-minute cap. The
previous ignore-region proposal remains unchanged and unapproved.
