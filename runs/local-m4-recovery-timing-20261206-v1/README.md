# M4 recovery CPU timing gate

From local commit `42499dec19c0dc06f0ec73536af319ae33b654c5`, ran
`bash runs/local-m4-recovery-timing-20261206-v1/run.sh` with CUDA hidden.
The first process used the wrong capitalization for the private native
prediction path and exited after 2.68 s before real-frame evaluation.
After correcting the path, the timing process finished in 92.80 s with
exit status 0, 616,512 KiB peak RSS and 125% process CPU utilization.
The combined process wall time was 95.48 s. Logs preserve both attempts.

The adapted seal matched the expected SHA-256. Verified all 17,992 prediction
artifacts against their immutable shard receipts and the original 8,996-frame
roster per method. Rehashed all 32 checkpoints and tied each adapted frame
to its held-out method's update-256 checkpoint, frozen reference and input
receipt. Verified M3 seal members and the unchanged scoring contract v1
SHA-256 `8b2d0cddeb5e07bda8ba25588820f89d2c4dc638354e699dddd799248a7fa488`.
All raw GT identities, classes, boxes, point counts and original orientations
matched paired frozen artifacts. Region-filtered GT corresponded frame by
frame. Vehicle is native output ID 1 in the resolved detector class list.
Perfect detection, empty prediction, empty GT and inclusive range-boundary
fixtures passed. Checked the block inventory against M3 for all widths and
reproduced six source and 24 frozen replicate values exactly. No sampled AP
values were recorded.

| CPU timing sample | Calls | Total seconds | Median per call |
| --- | ---: | ---: | ---: |
| Sealed source contrasts | 6 | 0.091 | 0.015 |
| Frozen target block draws | 24 | 2.136 | 0.099 |
| Paired adapted block draws | 48 | 3.994 | 0.090 |
| Adapted leave-one-block | 24 | 2.134 | 0.101 |

Read and verification preparation took 83.32 s. Two draws at all three
widths are a timing sample, with throughput sensitive to sampled frames
and concurrent machine load. Estimated production work is 1,997 s for
24,000 adapted bootstrap calls, 132 s for 1,098 target omissions across
both methods, 83 s for initialization/verification, and 60 s reserved for
point estimates, proposal recall, result reduction and serialization.
This gives about 38 minutes before contingency. Adding 50% to the
extrapolated evaluator time gives about 56 minutes. Request one **60-minute
CPU-only** execution ceiling, 2 GiB available RAM, and 100 MB of private
output space. Keep the measured single-process thread settings. Reuse the
sealed source and frozen replicate and omission results.

After approval, invoke `bash runs/local-m4-recovery-timing-20261206-v1/run-full.sh APPROVAL_JSON NEW_PRIVATE_OUTPUT_DIRECTORY`
from the repository and capture combined output in a new private log.
The approval record needs scope `adapted_scoring_and_uncertainty` and a
`scientific_adjudication` object with approved status, the prediction seal
SHA-256, documented authority and confirmation reference. Full scoring
awaits both that confirmation and runtime approval. Preserve partial
private output and the log if the ceiling is reached.

- [Proposal adjudication](adjudication.md)
- [Final research output structure](report-structure.md)
