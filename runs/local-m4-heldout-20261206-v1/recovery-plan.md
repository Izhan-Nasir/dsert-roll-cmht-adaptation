# Recovery measurement, pending separate approval

Use the pinned Waymo evaluator and contract v1. Keep released yaw,
the native Hungarian comparator at 0.50 Vehicle IoU, the identical
LiDAR center mask, common raw difficulty zero and all empty frames.
The prepared runner verifies all adapted artifact digests and exact
M3 rosters before loading any rows. It computes native AP, top-100
class-agnostic proposal recall, per-drive recovery and remaining gap,
paired A3 minus A4 and equal-drive means. Percentage recovery is
reported only with positive sealed point degradation and an entirely
positive joint interval. Negative and above-100% effects are retained.

The sampler consumes the same seed-2026 source-sequence draw in the
same RNG order as M3, then the exact target block draws at 50, 100 and
200 frames. It uses the stored frozen replicate values and feeds
identical original frame occurrences to A3 and A4; the pinned
operator gets fresh IDs for repeated occurrences. Reuse the sealed
M3 leave-one-unit results where valid and compute adapted drops
under the same omissions. Do not rerun the M3 baseline.

First request a five-minute CPU timing gate using two paired
replicates across three block widths, four drives and two methods
(48 native evaluations). Record artifact load and native-evaluator
times. Use the measured result to price 24,000 adapted bootstrap
calls, plus bounded point estimates, leave-one-block runs and 50%
contingency. The sealed frozen analysis took 1,135.86 s; based on
two adapted evaluations per frozen target draw, the provisional
range is 40–65 minutes, subject to the timing gate. No timing sample
or study scoring is authorized by the inference approval.

The final report must keep the frozen degradation and adapted
recovery contrasts separate. Independently executed native first
stage may differ within or outside elementwise tolerances solely
from FP32 reduction order. Report those differences, including
counts, ordered classes and per-GT proposal recall. No result may
be substituted from the frozen detector.
