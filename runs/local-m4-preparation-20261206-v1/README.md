# M4 CPU preparation and proposed feasibility gate

The external adaptation-only path leaves frozen inference untouched.
It uses the pinned dense target assignment and dense loss plus native
ROI target sampling and loss. Camera and range computation, including
the dense head, is frozen under no-grad. Only the pinned dense, ROI
and LiDAR branch flags are selected locally. Child normalization and
dropout stay in eval mode. Native ROI loss retains the graph through
the selected attention projections and shared convolution. This is
code inspection plus CPU preparation. CUDA behavior remains untested.

The fold-scoped scheduler chooses training drives uniformly in
expectation and original frames uniformly within each chosen drive.
Seed 2026 yields identical schedules for A3 and A4. All 8,996
eligible IDs, 17 exclusions and retained sensor hashes were checked.
There were no exact cross-drive retained sensor content matches.
Night timestamps are absent, so there is no cross-drive time overlap
test with night. The loader uses identity augmentation, the pinned
train data processor and avoids the upstream recursive empty-GT retry.
It retains empty-GT exposures and leaves native target handling intact.

CPU checks confirmed pinned actual checkpoint entry count, projection
shapes, 73,728/3,072 selected parameters in a matching synthetic
module tree, zero-effective A4 initialization and checksum journal
restore. The full model constructor creates CUDA tensors, so the
loaded model’s parameter and suppression checks are deferred to the
authorized GPU feasibility run. The fixture writes a synthetic
checkpoint with no training. No forward, backward or update was run.

## Pending execution request

After formal shared-stage confirmation, approve one independent A3
and one A4 update, each with four batch-one train-only exposures,
held-out night_rain_0. The first four fixed scheduler draws include
dusk, night 1 and night 2. A4 additionally checks zero-update
prediction compatibility on its first train-only frame before
training. Start both methods from the sealed original checkpoint.
Proposed combined ceiling is five minutes with one bounded retry
only for an identified recoverable failure. Run feasibility.py once
per method with its own private output and the post-approval record.
Use the standard environment and a GPU observer starting before the
launch. Record host RSS, device use, measured latency and gradients.
The eight production fits require separate approval and runtime
measurement. The chunk API records the sampler position, identities,
parameter tensors, optimizer and CPU/GPU RNG state. Real restore
from each first approved saved chunk should be tested in a fresh
consumer before relying on production recovery.
