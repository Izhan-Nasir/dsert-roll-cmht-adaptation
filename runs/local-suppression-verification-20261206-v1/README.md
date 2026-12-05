# Source-frame missing-modality verification

Event suppression, radar suppression, and post-intervention default
parity passed on original frame 67. S5 and SE retained three ordered
first-stage proposals, with exact labels and box/score parity at the
original tolerances. SE versus SER changed proposal count from three to
two, as permitted by the radar intervention. All final detections were
Vehicle: S5 three, SE three, SER two.

The [external overlay](../../overlays/dsert.py) uses the released model
factory in all states and leaves its structure and checkpoint values in
place. Defaults return the original model without forward or dataset
overrides. Enabled event suppression uses a metadata view with only RGB
and thermal camera reads, bypasses the event encoder, and uses
[event_fusion.py](../../overlays/event_fusion.py) for both fusion
instances. The camera_2 slot is initialized to zero and bypasses
projection and attention; RGB and thermal follow the pinned computation.
The active x_conv3 gate received and emitted exact zero event features.
An isolated two-voxel fixture supplied a synthetic projector and ran
the actual density-query attention, gate and downstream fusion on the
two retained cameras. No released switch was toggled in the real run.

SER skipped radar point reads, radar transforms, the three radar CPU
processors, and the radar VFE, 3D backbone, BEV mapper and 2D backbone.
Radar's input to the original dense fusion projection was exactly
zero. The original sparse union received empty radar tensors and its
five learned projections received exactly zero radar channel halves.
LiDAR coordinates were preserved at all five scales. The input batch
contained zero radar rows, so neither upstream radar sentinel was
created. The separate LiDAR sentinel was preserved.

Each source state used an isolated symlink input tree with omitted
sensor files absent. Python file-open, NumPy load and OpenCV image-read
traces cover the upstream loader interfaces. The six original files
were rehashed after the tests. The three model state digests matched
before and after inference, including checkpoint buffers, and matched
the previously accepted default-overlay state fingerprint. The S5
result passed the full-precision comparator against the earlier
unmodified baseline. All raw output arrays remain private; the
state summaries contain their SHA-256 checksums.

The first series stopped in the optional fixture after completed S5 and
SE forwards because my audit used the Conv field in_channels for a
Linear layer. The retry used in_features, fresh SE/SER directories and
the remaining combined execution ceiling. No threshold, tolerance,
checkpoint or upstream file changed. See execute.log, execute-fixture-fix.log
and the corresponding per-process logs and file-access/feature receipts.

Successful process times were 21.38 s, 23.81 s and 23.03 s for S5,
SE and SER respectively. The first SE attempt consumed 22.67 s, for
90.89 s across all processes. Synchronized audited forwards took
0.327 s, 0.321 s and 0.287 s. Peak process RSS was 8.10 GiB.
PyTorch allocation/reservation peaks in MiB were 668.2/790,
662.6/768 and 653.5/764. GPU samples used nvidia-smi's 150 ms
interval. Host-wide peaks were 98% compute activity, 87% memory
activity and 5,241 MiB of VRAM in use; sample means were about 32%
compute activity and 13–15% memory activity across the two series.
These include initialization and unrelated GPU activity.

The [staging review](milestone-staging-review.json) checked the earlier
139 entries. The scan flagged no credentials, signed URLs, private-data
or binary extensions, or files over 2 MiB. Exclude the stale staging.tmp
entry, which referred to an already removed bookkeeping file. No
stage, commit or push was made. See [next checks](next-checks.md).
