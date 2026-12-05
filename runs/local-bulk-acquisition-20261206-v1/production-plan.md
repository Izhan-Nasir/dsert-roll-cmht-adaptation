# Frozen production preparation

The commands below produce a roster-only dry plan by default. After separate inference approval, append `--execute-after-approval` after the depth argument. Initialize one persistent model for each mode, preserve original thresholds and state, use one FP32 frame per forward and one CPU producer with depth two. Depth zero is the reference and fallback.

```bash
bash runs/local-bulk-acquisition-20261206-v1/run-production.sh S5 2
bash runs/local-bulk-acquisition-20261206-v1/run-production.sh SE 2
bash runs/local-bulk-acquisition-20261206-v1/run-production.sh SER 2
bash runs/local-bulk-acquisition-20261206-v1/run-production.sh CMHT 2
```

Each source mode has exactly 352 frames and frozen CMHT has 8,996, for 10,052 total forwards. Proposed serial execution limits are three minutes per source mode and 60 minutes for CMHT, for 69 minutes combined. The earlier prepared-input inference estimate was 34.4–51.1 minutes inclusive of preparation, serialization and 20% contingency. The ceilings allow additional mount digest verification and cold I/O. Verify baseline RAM/VRAM and record 100 ms device samples. Verify input shard hashes, origin IDs, per-frame suppression, finite outputs, original numeric tolerances against independent references, expected output coverage and unchanged frozen state. Verified output shards have read-only receipts. Per-frame records support resuming unfinished shards after artifact verification. Raw predictions and telemetry stay private. Roster-only dry plans and syntax were verified. The production execution path awaits the next approval.
