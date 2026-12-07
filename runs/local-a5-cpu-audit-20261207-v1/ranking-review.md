# CPU review of the A5 nine-frame diagnostic

Read the checksummed baseline and update-32 final Vehicle arrays.
The original files contain final boxes/scores and per-GT proposal
summaries, with no full proposal arrays, logits or lineage. Reuse the
sealed proposal summary. Equal-drive mean proposal IoU was 0.407→0.493
and mean best final IoU was 0.355→0.493. Proposal recalls remained
6/7 versus 4/7, 4/7 versus 4/7 and 1/7 versus 1/7 after versus before
at IoU 0.25, 0.50 and 0.70.

## Detection correspondence and ranking

Independent yaw-only IoU Hungarian matching pairs detections across
the two runs at IoU ≥0.30 in each frame. GT matching uses IoU ≥0.50.
These descriptive assignments are separate from native Waymo scoring.
Forty-three detections corresponded, 29 appeared and five disappeared.
All 29 appeared detections were unmatched, all five disappeared
detections were previously unmatched. One retained detection gained
GT-match status and one lost it. Median retained confidence change
was −0.01224, range −0.07531 to +0.10898.

| Drive | Appeared / disappeared / retained | Localization unmatched | Duplicates | Remaining unmatched |
| --- | --- | --- | --- | --- |
| dusk_clear_0 | 8 / 3 / 6 | 1→6 | 0→0 | 8→8 |
| night_rain_1 | 5 / 2 / 17 | 0→0 | 1→1 | 16→19 |
| night_rain_2 | 16 / 0 / 20 | 0→0 | 1→1 | 18→34 |

Duplicate means a second IoU ≥0.50 detection near an already matched GT.
Localization means another unmatched detection reaches IoU ≥0.10.
Known unsupported raw cuboids were also checked at IoU ≥0.25. None
met that comparison. Remaining unmatched detections are ambiguous in
the absence of verified exhaustive annotation or independent visual
adjudication. Incorrect-class rates cannot be estimated from saved
Vehicle-only arrays. These bins do not establish physical false alarms.

Baseline matched scores were [0.8570, 0.8010, 0.5351], at ranks 1–3.
After update 32 they were [0.7996, 0.6441, 0.5404], at ranks 2–4.
One unmatched detection outranked all three under the fixed assignment,
at night 2 frame 330, score 0.82087. The remaining unmatched scores
fell below the lowest fixed-assignment matched score. Unmatched median
score fell 0.05498→0.03897. At fixed cutoff 0.50, exploratory precision
fell 0.75→0.60 with recall unchanged at 3/7. The full score sweeps and
per-drive rankings are in rank-audit.json.

The native 101-cutoff Waymo replay independently reproduced pooled AP
43.928566575050354 at both endpoints. At maximum recorded recall 3/7,
plain native precision reaches 1.0 at cutoffs 0.51–0.53 before and
0.55–0.64 after. Native matching at each cutoff can differ from a
single assignment over all retained detections. Both native curves
retain a precision-one envelope over their achieved recall even as
low-cutoff precision fell. This accounts for the observed unchanged
AP more directly than saying every additional unmatched detection ranked
below every TP. The sweep establishes no production threshold.

## ROI audit

Native LoGo aims for 64 foreground out of 128. Foreground sampling
uses IoU ≥0.55, easy background <0.10, and hard background [0.10,0.55).
The hard-background target share is 0.80, capped by available indices.
With both pools present, foreground is drawn without replacement up
to the cap. Foreground-only images and background draws use replacement.
Soft classification targets interpolate IoU 0.25–0.75. Regression uses
strict IoU >0.55. Native BCE averages valid labels; regression divides
by max(valid foreground,1), and the corner loss averages valid
foreground. Thus positive/soft classification and sampling foreground
are different counts.

Saved samples give 69 foreground and regression-valid rows, 148 hard
background rows and 7,975 easy background rows. Foreground counts were
8 dusk, 43 night 1, and 18 night 2. Three frames had no sampled foreground
across any exposure, including dusk 3248. In mixed pools, the low
uncapped foreground count equals the available foreground selected in
that exposure. The receipt stores only sampled IoUs, so a general
pre-sampling availability histogram or exact candidate identities cannot
be reconstructed. Some in-region-empty scenes have native training GT
outside the evaluation region. The imbalance agrees with native
background filling when few eligible foreground proposals exist. There
is no observed evidence of a sampler implementation fault. Annotation
coverage and proposal quality may both constrain the native pool.

## New evaluation and trace, pending approval

Update 16 checksum, phase, roster, original checkpoint identity,
parameter census and 22 dense optimizer slots at step 16 verified on CPU.
The prior fresh-process restoration already passed. The prepared
update16_eval.py restores into a fresh original model and checks the
ROI state bitwise. Request exactly nine forwards under a 90-second
ceiling, FP32, 7,500 MiB free, same nine frames, no gradients or updates.
Use timeout --kill-after=5s 85. Approval must bind the exact roster hash,
scope a5_update16_nine_forward, nine forwards and 90 seconds. Reuse
saved baseline and update-32 outputs. Fresh restore previously took
10.58 seconds; allow around 25–40 seconds including initialization,
inputs, nine forwards and integrity checks.

For an exploratory trace, pick the dusk GT with largest positive
best-proposal IoU change (frame 3258) and the frame containing the
highest-scoring update-32 fixed-assignment unmatched detection
(night 2 frame 330). Trace both frames at baseline, update 16 and
update 32. This is six instrumented forwards standalone, or four
additional forwards if the two update-16 traces are captured during
the nine-frame probe (13 total). Request a separate 120-second ceiling
for the combined 13 forwards after implementing and verifying hooks.
At the measured setup and restore times, budget roughly 45–75 seconds
plus contingency.

Identity starts at (frame, head, class, heatmap row/column, decode index).
Capture dense heatmap scores, decode outputs and filter masks before
NMS, then index the same IDs with the actual returned NMS selections.
Carry survivors through concatenation and ROI padding using an invalid
ID sentinel; record ROI input IDs, raw classification logits and
regression offsets, refined boxes and final combined scores. Native
score is sqrt(sigmoid(ROI logits) × dense ROI score). The released final
postprocessor splits Vehicles, concatenating them without its
non-Vehicle final NMS. Record that bypass and exact keep indices for
other classes. Confirm traced final outputs against uninstrumented
saved values with existing tolerances. Do not infer lineage by final
array position across runs. No GPU was run for this review.

## Supervision and choice of configuration

Keep BicycleRider unmapped. The 28 known in-region cuboids already
reviewed are candidates for negative-only ambiguity regions. Project
their oriented footprints into actual dense cells and test exact
intersection and agreed margin sensitivity without selecting a
production margin from these nine frames. In ROI assignment, exclude
known-unsupported overlaps from the background candidate pool before
drawing, preserving valid supported foreground and approved soft
targets. Normalize BCE over supervised elements and native focal
over supported positives, with the native zero-positive behavior
checked separately. The existing CPU fixture verifies positive
precedence and zero derivative for a masked negative. No ignore policy
was enabled. Annotation completeness outside known footprints remains
unverified. Do not equate the evaluation mask with verified background.

Prioritize A5-Dense checkpoint evaluation. A5-Joint is only observed
at the final endpoint, so the added unmatched detections cannot yet
be attributed to its ROI weights. A5-Corrected is a targeted production
candidate only if trace or annotation evidence supports a particular
change. Require scientific approval for any new supervision or sampler
rule and explicit execution approval for either GPU probe. No longer
training or held-out evaluation is proposed here.
