# Recovery report structure

| Output | Content |
| --- | --- |
| Source ablation | S5, SE and SER Vehicle 3D AP and paired S5−SE, SE−SER and S5−SER contrasts from the immutable M3 seal. Distinguish shared-stage proposal equality by construction from independent full-forward numerical equivalence. |
| Frozen degradation | S5 and frozen AP, S5−frozen loss and proposal recall by drive, plus the equal-drive mean. The prespecified benchmark is the sealed mean loss of 27.783047 AP points. |
| Adapted AP | Frozen, A3 and A4 AP by held-out drive and equal-drive means. Include evaluated frame, GT, top-100 proposal and detection counts. |
| Absolute recovery | A3−frozen and A4−frozen in AP points, their remaining S5 gap and paired 95% intervals. Show every drive and equal-drive means on a common AP-point axis with a zero reference. |
| Percentage recovered | Show 100 × (adapted−frozen)/(S5−frozen) for eligible drives with paired 95% intervals and validity fractions. Retain negative and above-100% values. Mark ineligible denominators explicitly. |
| A3 versus A4 | Paired A3−A4 AP by drive and equal-drive mean, with intervals and a zero reference. |
| Cost | Report 73,728 trainable parameters for A3 and 3,072 for A4 with measured training and held-out inference resources from sealed receipts. |
| Qualitative comparisons | Use the neutral examples selected from the frozen evidence before adapted scoring. Show the same frame, viewing geometry, annotations, modality policy and thresholds for frozen/A3/A4. Keep private imagery and predictions local. |
| Limitations | Report drive/weather/lighting confounding, annotation support, yaw-only primary geometry and sealed tilt sensitivity, radar Doppler uncertainty, missing night timestamps, block-size and leave-one-unit sensitivity, and the strict proposal compatibility misses. |

Use the sealed M3 point estimates, source-sequence draws, frozen target draws,
and leave-one values. Adapted evaluation has 1,000 replicates per width with
seed 2026 and 100-frame primary blocks. Retain 50- and 200-frame sensitivity
and report leave-one-source-sequence and leave-one-target-block influence.
Preserve identical target occurrences across methods, calculate ratios within
each joint replicate, and record valid replicate fractions. Keep qualitative
examples fixed regardless of direction or magnitude of the adapted results.
