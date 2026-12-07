# DSERT-RoLL to CMHT

A held-out-drive study of multimodal Vehicle 3D detection transfer and
parameter-efficient adaptation. Frozen target AP fell **27.783 points**
relative to the S5 source baseline. A3 and A4 changed mean frozen target
AP by **−1.408** and **−0.783** points. The paired A3−A4 interval includes
zero. [Full results](runs/local-m4-recovery-final-20261206-v1/tables.md)

## Study design

The pinned DSERT-RoLL detector uses LiDAR and radar for first-stage BEV
fusion and proposals, and camera features in ROI refinement. Source
ablations separately suppress events and then radar. CMHT uses the
released calibration and annotations, event suppression in every drive,
and radar suppression for night drives. Converted frames retain their
original IDs and rotations. All primary comparisons use the frozen common
Vehicle mapping, LiDAR-center scoring region and Waymo 3D evaluator.

A3 updates selected ROI matrices. A4 uses low-rank adaptation of those
matrices. Four leave-one-drive-out folds start from the released checkpoint
and use the same schedule for both methods. Study contrasts are paired,
with whole-sequence source draws and 100-frame target blocks plus
50- and 200-frame sensitivity analyses.
[Method and scoring contract](runs/local-bulk-acquisition-20261206-v1/scoring-contract-v1.json)

## Research package

- [Reproduction guide and milestone map](reports/reproduction.md)
- [Quantitative figures](runs/local-m4-recovery-final-20261206-v1/figures)
- [Final panels, qualitative selection and failure analysis](runs/local-m5-final-20261206-v1/README.md)
- [Scientific limitations](runs/local-m4-recovery-final-20261206-v1/limitations.md)
- [Original handover](Agent_context_purpose_and_restrictions.md), [decisions](DECISIONS.md), and [progress](PROGRESS.md)

Private data, imagery, checkpoints and prediction arrays remain in the
approved local storage. The Git package includes code, aggregate findings,
and checksums for reopening the private evidence.
