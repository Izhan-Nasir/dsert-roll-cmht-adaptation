# Final paired recovery evaluation

The starting commit is `fd57ea294c4708c1bef7f2cb659ff4b51bcd32ad`.
[Approval](approval.json) records the authorization for the independent
adapted predictions and the 60-minute CPU-only evaluation separately from
the prediction and measurement seals. [Limitations](limitations.md) record
the approved scientific interpretation and the retained strict proposal
tolerance failures.

The run uses the original scoring contract and pinned Waymo evaluator.
Source and frozen target measurements come from the immutable M3 seal.
Each 1,000-replicate analysis uses the same seed-2026 source-sequence
and target-block draws as M3, with 100 frames as the primary target block
width and 50 and 200 frames for sensitivity. A repeated occurrence gets a
fresh evaluator ID. The adapted predictions supply their actual proposals
and detections. No training, GPU forward, or full baseline recomputation is
needed.

[Tables](tables.md) contain point estimates, paired intervals, detection
counts, proposal recall, block-size sensitivity, leave-one-unit ranges, and
computational costs. [Machine-readable results](results.json) retain full
precision. The `figures/` directory contains ten figures as 320 dpi PNGs
and SVGs. The private seal preserves the replicate arrays, per-unit
omission values, frozen inputs and evaluator identities by digest, and
the final publication artifacts. The complete private archive is
`~/dsert-build/private-M4-recovery-seal-20261206-v1`.

[Command](command.txt), [implementation hashes](implementation.sha256),
[input identities](input-identities.json), [execution log](execution.log),
and [fresh-process seal verification](fresh-seal-verification.log) record
the execution and verification. The output verifier independently
reconstructs paired contrasts and ratios from the archived arrays and
checks the published intervals and omission inventories without evaluating
detections again.
