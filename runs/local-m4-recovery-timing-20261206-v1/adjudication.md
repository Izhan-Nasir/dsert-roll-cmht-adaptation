# Proposal compatibility adjudication pending confirmation

Keep the independent native A3 and A4 predictions in the primary recovery
evaluation, subject to documented scientific confirmation. The recommendation
applies to the sealed prediction set identified by SHA-256
`e2cccce3046584fa277084aa069f6924bfd2ded1957d7e1273e6712e43a9f1d3`.

Ordered boxes failed `rtol=1e-5, atol=1e-6` for 682 of 17,992
frame-method predictions. All 702 failing elements were lateral center
coordinates (513, largest failing difference 7.63e-6 m) or yaw
(189, largest 1.358986e-4 rad on A4/night_rain_0). The largest lateral
difference across all elements was 1.53e-5 m, within tolerance at that
element. Other coordinates and dimensions passed. The JSON audit records
per-model percentiles, coordinate counts and maxima.

| Drive | A3 failed frames | A4 failed frames | Frames per method |
| --- | ---: | ---: | ---: |
| dusk_clear_0 | 117 | 133 | 3,377 |
| night_rain_0 | 150 | 148 | 3,108 |
| night_rain_1 | 45 | 56 | 1,864 |
| night_rain_2 | 14 | 19 | 647 |
| Total | 326 | 356 | 8,996 |

Counts and ordered class IDs matched on every frame. All ordered proposal
scores passed tolerance. Per-GT top-100 proposal recall and frozen state
integrity passed the sealed production checks. There is no demonstrated
change in proposal capability at the tested recall threshold. Small
geometric differences remain measurable and may affect later computations.
Historical frame-76 tests established native FP32 accumulation-order effects
in that diagnostic. The cause of every held-out miss was not isolated.
Shared-stage S5–SE proposal equality is by construction. The historical
independent full-forward compatibility failures remain in the record.

Keep the original tolerance and actual proposal artifacts. No substitution,
rerun or change to the scoring contract is proposed. Scientific confirmation
and separate execution authorization are required before adapted scoring.
This record supersedes the earlier recovery plan's blanket attribution
to FP32 reduction order.
