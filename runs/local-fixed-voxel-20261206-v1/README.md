# Fixed-order FP32 LiDAR voxel mean

This external opt-in override runs the pinned LiDAR coordinate and
membership calculation. It groups features by voxel and the original
filtered point row index, visits ranks sequentially, and assigns one
row per active voxel at each rank. It starts at FP32 zero and divides
the resulting FP32 sum by the unchanged count. Integer prefix offsets
are used for indexing only. The native path stays available and the
radar, event and detector code is unchanged.

The captured three points, a mixed three-voxel fixture with a singleton,
signed values, varied occupancy and cancellation, and the complete
captured frame-76 reduction replay each matched an independent FP32
reference exactly across eight repetitions. The full replay covered
42,608 points and 21,697 voxels. The real-frame audit also verified
identical native-vs-fixed frame-76 LiDAR inputs, membership, coordinates
and counts.

All six authorized forwards completed in 50.80 seconds including
synthetic tests and model setup. Both frame-76 within-mode repetitions,
both frame-76 S5/SE pairings, and frame-67 S5/SE were bitwise equal
through the captured proposal path. This includes coordinate-aligned
sparse features, BEV, dense-head outputs, decoded boxes and scores,
NMS indices and ordered proposals. There were ten proposals for frame
76 and three for frame 67. Within-mode frame-76 final detections were
not bitwise repeatable although all elements passed the original
tolerance. The maximum final box change was 2.3841858e−7 for S5 and
3.8146973e−6 for SE. The trace does not identify the downstream
operator responsible for those small differences. Cross-mode final
prediction differences remain expected and were recorded separately
from the first-stage proposal gate.

Frame-67 corrected S5 matched both sealed production and independent
smoke S5 under the original tolerance. Both frame-76 corrected S5
runs matched the instrumented native S5 under the tolerance, but
each failed against the sealed production S5 on one proposal box
element and one final box element. The maximum differences against
sealed frame 76 were 7.6293945e−6 for proposal boxes and 7.0930e−6
for final boxes. Counts and ordered classes agreed. All 1,320 state
entries and original 121,712,405 parameters passed original coverage
and the frozen digest was checked before and after each forward.

On the captured frame-76 input, 20 synchronized median reduction times
were 0.206 ms native and 89.480 ms fixed, an extra 89.274 ms.
Additional peak allocated bytes for the reduction were 1,364,992
native and 3,854,336 fixed. The largest voxel occupancy was 3,063
on frame 76 and 4,276 on frame 67. One operation per point rank in
the busiest voxel dominates the current implementation. Instrumented
forward and full-memory measurements are separate in comparison.json.
This is a measured reduction-only cost, not a production-throughput
estimate.

The corrected proposal path passed its internal equivalence test.
Native reference compatibility did not pass. Stop for scientific
review and keep all 367 original artifacts. If approved, use one
versioned implementation across frozen source, all four targets and
later adaptation. Do not mix native and corrected artifacts. Rerun the
352-frame S5 baseline and the complete other source modes after
approval. A four-forward target check and execution amendment are
drafted, not authorized. Rebudget production for the measured overhead
or separately validate a faster kernel that keeps each voxel's exact
FP32 addition order. No study AP, production inference or training ran.
