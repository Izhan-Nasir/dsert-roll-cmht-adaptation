# What the experiment measures

The source detector uses Livox LiDAR and 4D radar to propose objects, then refines boxes with camera features from left RGB, thermal and event sensors. CMHT uses a 32-channel spinning LiDAR, different optics and calibration, and has no event camera. Objects missed by the range-based proposal stage may remain unreachable by the trainable refinement layers. Cache Vehicle proposal recall at IoU 0.5 with the top 100 proposals per frame to diagnose that limitation.

### Comparisons on the same checkpoint

| Symbol | Where to run | Inputs and purpose |
|---|---|---|
| S5 | Fixed source validation pilot | All five modalities. This measured AP anchors the total drop. |
| SE | Identical source IDs | Suppress event. S5 − SE measures the source event intervention. |
| SER | Identical source IDs | Suppress event and radar. SE − SER measures the additional source radar intervention with event already suppressed. |
| Z_d | Each CMHT drive separately | Frozen model. Dusk uses radar with event suppressed. The three night drives suppress radar and event. |
| A3_d, A4_d | Same eligible target IDs as Z_d | Score each adapted model on the one drive excluded from its training fold. |

Report **degradation** as S5 − Z_d in AP points. Dusk decomposes into (S5 − SE) + (SE − Z_d). For each night drive use (S5 − SE) + (SE − SER) + (SER − Z_d). The last term includes differences in labels, scenes, timing, optics and sensor geometry. The control estimates an intervention on source. CMHT alone cannot tell us the value an event camera would have added.

Report **recovery** as A3_d − Z_d and A4_d − Z_d; remaining gap is S5 − A_d. Keep negative recovery and remaining gaps of either sign. Report percentage recovered only if the total drop and its full interval are positive. Each drive has its own row. An equal-drive mean is secondary. Dusk is clear and all night drives are rainy, so this design cannot identify a weather or lighting effect.

### Proposed scoring contract

1. Map Car, Truck, Van, Bus and LongVehicle to Vehicle. Preserve the detector’s native heads. Keep pedestrian counts for failure review. There is no CMHT bike class.
2. Apply the same inclusive forward sector (azimuth ±35°, horizontal radius ≤70 m, box center in LiDAR coordinates) to both predictions and ground truth. Check annotation coverage first. Disable the wrapper’s extra field-of-view filter. Log counts before and after masking.
3. Use the pinned Waymo 3D Hungarian evaluator, Vehicle IoU 0.50, identical thresholds and NMS. Assign eligible GT raw difficulty zero on evaluation copies to obtain Level-1 output. Keep original difficulties for audit and count real LiDAR returns before sentinels. Apply no additional points-per-box cut.
4. Emit one record per eligible frame, including empty frames. With positive GT and zero detections, expect AP zero. With zero eligible GT, mark AP unestimable. Verify fixtures before accepting detector metrics.
5. Estimate 95% percentile intervals with 1,000 replicates, seed 2026. Resample source sequences together across S5/SE/SER. Within each drive resample contiguous 10-second blocks together across Z/A3/A4. Split blocks at gaps, keep the terminal partial block, give duplicate frames fresh metric IDs and recompute AP. Reuse each source draw for all four contrasts. Check 5- and 20-second sensitivity. If night time axes need reconstruction, verify cadence and gap handling before implementing this rule. Report valid replicate counts. These intervals condition on these drives and training seed.

### Proposed adaptation recipe

Hold out each whole drive once. Start every fit from the original checkpoint. Use the other three drives for all training, including retries for empty GT. Check file identities and times for cross-fold overlap. Lock the recipe and example-selection rule before examining predictions.

| | A3 | A4 |
|---|---|---|
| Placement | Camera fusion attention value and output projections, plus ROI head second shared 1×1 convolution | Same three matrices |
| Update | Full weights of those matrices | Additive rank-4 factors, alpha 4, one factor per pair initialized to zero |
| Expected trainable weights | 73,728 | 3,072 |

Verify actual names, shapes, counts and gradients. Freeze other parameters, biases and normalization statistics. Use FP32, batch one, accumulate four frames per update, AdamW at 0.0001, zero weight decay, 256 updates per fit, seed 2026. Give each training drive equal expected weight. Pair the sample order and identity augmentation across methods. Evaluate the fixed final update. Four folds × two recipes gives eight fits. Check exact initial A4 parity, finite losses and frozen buffers when training is authorized. The broader scoring contract, recipe and compute budget are proposals for sign-off. Audit approvals are recorded separately. [Decision history and full protocol](../DECISIONS.md)
