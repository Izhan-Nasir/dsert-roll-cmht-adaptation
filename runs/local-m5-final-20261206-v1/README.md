# M5 study closure

[Fresh verification](verification.json) reopened the M3 and recovery checksum
manifests, rehashed 10,052 frozen and 17,992 adapted predictions and 32
checkpoints, confirmed the pinned upstream revision and original model hash,
and reconciled all reported signed primary values. No detector, training or
bootstrap job was repeated. The first verification attempt treated all
frozen entries as source-projected records. The corrected verifier handles
the target schema and still verifies its original artifact directly.

[Primary tables](../local-m4-recovery-final-20261206-v1/tables.md) and ten
[quantitative figures](../local-m4-recovery-final-20261206-v1/figures) show
paired intervals, per-drive results, sensitivity, proposal recall and costs.
[Panel A](figures/panel-A-transfer.png) combines source ablation and frozen
transfer loss. [Panel B](figures/panel-B-recovery.png) shows recovery, gap
and the direct paired difference on a shared drive roster. Both panels
are available as PNG, PDF and SVG.

## Private qualitative comparisons

Each view uses the same frame, axes, limits and perspective for frozen, A3
and A4. The original RGB and thermal views accompany the LiDAR and
top-100 proposal layers. Retained radar is drawn on dusk only. The
yardstick for matches is Vehicle, yaw-only 3D IoU 0.50, and the sealed
center mask. For descriptive assignments, this audit uses an independent
Hungarian implementation at one operating point (all retained scores).
This is an exploratory assignment, with potential geometric rounding/tie
differences from native Waymo AP. Proposals are matched class-agnostically.
An example labelled success demonstrates proposal coverage and a final
match to the same GT. The saved output cannot prove which individual proposal
produced that final detection.

| Drive | Neutral | Earliest proposal miss | Earliest success | Supplemental earliest failed refinement |
| --- | ---: | ---: | ---: | ---: |
| dusk_clear_0 | 2459 | 90 | 90 | 129 |
| night_rain_0 | 1879 | 0 | 0 | 315 |
| night_rain_1 | 953 | 22 | 0 | 662 |
| night_rain_2 | 326 | 0 | 11 | 24 |

The 14 unique scenes, each with PNG and PDF, detailed confidences and
matching receipts remain in `~/dsert-build/private-M5-qualitative-20261206-v1`.
Only aggregate evidence and checksums enter Git.

## Descriptive failure analysis

The frozen runs missed top-100 proposal coverage on 398, 948, 214 and 114
eligible GT in dusk, night 0, night 1 and night 2, respectively. These
counts were identical in both adaptations. Across drives, misses rose from
1,078/5,400 at 0–20 m to 577/1,228 at 20–40 m and 19/20 at 40–70 m.
The far bin contains only 20 eligible objects. All 93 zero-point objects
were missed and 34/35 objects with 1–4 points were missed. Range and
density covary and these are descriptive strata.

Night 0 offered the most proposal-covered but final-unmatched GT in frozen
outputs (166). A3 reduced that count to 104 and gained 98 fixed-cutoff GT
matches while losing 4. Among all final detections at that cutoff,
unmatched detections fell from 28,208 to 27,917, and mean matched IoU
rose from 0.640 to 0.655. The other drives had 5, 10 and 1 proposal-covered
but unmatched GT before adaptation. A3 still gained some matches there,
but the AP point estimates declined. AP also depends on ranking across
thresholds. The fixed-cutoff results do not isolate a causal explanation.

At this operating point matched confidence was lower in both adaptations
on all drives, with a smaller reduction for A4 than A3. For example on
night 0, mean matched confidence was 0.609 frozen, 0.445 A3 and 0.557 A4.
A4 made smaller changes in GT match identity and suffered smaller AP
point losses on the three declining drives. That is descriptive evidence.
It does not establish general equivalence, overfitting, rank limitation
or weather-specific causation. See the full [exploratory counts](qualitative-summary.json)
and [scientific limits](../local-m4-recovery-final-20261206-v1/limitations.md).
