# Reconciled M3 native shared-stage seal

Authoritative private seal is ~/dsert-build/private-M3-sealed-v1-W6eREP.
Run sha256sum -c SHA256SUMS from that directory and run verify_m3.py
under the pinned legacy environment to reopen receipts, checksums and
paired proposals. The digest inventory identifies SHA256SUMS,
M3-record.json, scoring-inputs.json and scoring-contract-v1.json in
that order. The archive in sealed-code contains byte-for-byte source
copies, without data, weights, predictions, images or replicates.
This reconciliation reverified 26 prediction and frame receipts,
10,052 scoring artifacts and their producer entries, and 352 exact
proposal pairs. All 17 exclusions and exact original frame sets agree.

Historical independent S5/SE failed eligibility for the proposal
equivalence gate on frame 76. The fixed-order LiDAR diagnostic
established accumulator order and passed small corrected proposal
tests. The sealed-native compatibility failure at frame 76 and
manual persistent fixed-order failure remain part of the record.
They were not rerun.

Native shared-stage v1 snapshots the pre-ROI S5 range computation
while retaining separately prepared event-free camera inputs and
separate SE camera and ROI work. Thus S5/SE proposal equality is by
construction. Independent full-forward proposal equivalence was
never established. The reported trial validated two frames and a
production pilot before full production. SER and target modes ran
independent native forwards. Full production took about 25m17s and
peaked at around 8.70 GiB PyTorch reserved VRAM in the private logs.

The point-estimate and uncertainty records are sealed native Waymo
results. Equal-drive mean total transfer loss was 27.783 AP points
with 100-frame block 95% interval 16.96–38.07. Event loss was −0.305
points with interval spanning zero. Additional radar suppression
loss was 3.837 points with interval 2.21–5.99. All 1,000 replicates
were estimable. The tilt-tail companion matched yaw on evaluated
fixtures and observed no cutoff-level TP-count change across its
55 predeclared tail GT. Label completeness and cross-release dusk
Doppler equivalence remain unverified. Results are descriptive.

## Pending approval

Confirm native shared-stage v1 specifically for the primary S5/SE
contrast and state its by-construction limitation in the paper.
Record approval as a companion to the private seal. The seal itself
states confirmation is pending. A separate bounded M4 feasibility
approval is still required. No eight-fit authorization exists.
