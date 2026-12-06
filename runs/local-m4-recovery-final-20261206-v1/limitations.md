# Scientific interpretation and numerical compatibility

The evaluation measures held-out-drive performance on the frozen CMHT
population. Preserve the 17 exclusions, released annotation support and
common scoring region, Vehicle mapping, common Level-1 treatment, and
Vehicle 3D AP at IoU 0.50 with the native Waymo Hungarian matcher. The
yaw-only primary evaluation does not represent tilt. Preserve the sealed
M3 tilt analysis and original annotation orientation.

Events are suppressed on all target drives. Radar is retained at dusk and
suppressed at night under the approved input policy. Dusk Doppler sign
and units remain uncertain. Dusk/clear and night/rain are confounded, and
released annotation support limits generalization. The mismatch between
source and target involves joint differences in sensors, conditions and
data collection. Source modality removal is a descriptive contrast.
Missing original night timestamps and limited independent recording
units constrain interpretation of the contiguous-block bootstrap. Report
50- and 200-frame sensitivity and leave-one-unit results alongside the
100-frame primary analysis.

The approved independent adapted predictions preserve the 682 strict
ordered proposal-box tolerance misses (326 A3 and 356 A4). Maximum
failing lateral difference was 7.63e-6 m and maximum yaw difference
was 1.36e-4 rad. Proposal counts, ordered class IDs and per-GT proposal
recall matched. Proposal scores passed the unmodified tolerance and
frozen parameters and buffers passed integrity checks. The cause of
each numerical discrepancy remains unresolved. Native shared-stage S5–SE
proposal equality was by construction. The recorded independent
full-forward compatibility failures remain part of the evidence.

Recovery and A3−A4 intervals are paired. A paired interval covering zero
does not establish either superiority or equivalence; no noninferiority
margin was specified. Percentage recovery is defined only for positive
original degradation with its entire paired confidence interval above
zero. Retain negative recovery and values over 100%. A training loss
or trainable parameter count is not evidence of held-out AP recovery.
