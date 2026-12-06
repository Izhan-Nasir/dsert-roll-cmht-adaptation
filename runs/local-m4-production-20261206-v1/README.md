# M4 production training complete

Executed eight serial 256-update fits from independent original
checkpoints, under 152 minutes. All 2,048 updates and 8,192 train-only
frame exposures verified, with 32 checksummed checkpoints and
fresh-process restoration of all four checkpoints per fit. Each
A3/A4 held-out pairing has an identical exposure schedule and no
held-out training access. The verified fold audit found no retained
sensor file content overlaps. Missing night timestamps limit
independent time-overlap conclusions.

Every update preserved frozen weights and buffers, checked finite
losses and gradients and verified effective changes in the three
selected matrices. Every exposure checked exact-zero event gating,
night radar suppression and the retained dusk radar path. The
native dense + ROI objective and original batch-one FP32 semantics
were retained. No failure or retry occurred. No held-out accuracy
was computed for checkpoint selection.

Training and restoration process wall time totaled 3,697.08 seconds.
Peak PyTorch allocated/reserved were 3,488,677,376/4,771,020,800 B.
Peak total device use was 8,350 MiB at up to 57 °C. Peak host process
RSS was 8,510,376 KiB and WSL swap usage peaked at 99,652 KiB.
Mean steady compute utilization was 36.10% from 2,847 one-second
samples; none reached 80%. Timing includes serial preprocessing,
synchronization and per-update full frozen-state integrity checks.
The run stayed within budget without changing those safeguards.

The exact private checkpoint root is
~/dsert-build/private-M4-production-20261206-v1. For every fit the
four filenames are update-0064.pt, update-0128.pt, update-0192.pt
and update-0256.pt. Use the last one only for held-out evaluation.
Summary.json lists all SHA-256 references, paired schedule digests,
frozen digests, timings, gradient norms and effective weight
changes. Loss-curves.png shows all eight observed per-update curves.
These are training losses, not measures of adapted accuracy.

The 17,992-frame held-out launcher was prepared and dry-planned
only. Adapted inference and statistical analysis await separate
approval. No previous M3 inference, study scoring or bootstrap ran.
