# Recovering Vehicle AP on CMHT

**Architecture constraint for future fits.** Follow the [fixed-architecture decision](DECISIONS.md). The proposed center and height trial would unfreeze existing output convolutions. Any capacity comparison would unfreeze additional existing weights within the same detector. This constraint supersedes the earlier option below to refit A4 using rank-four factors.

**Held-out result, 7 December 2026.** The locked recipe achieved 65.53% AP on night_rain_2 versus 65.01% frozen (+0.51 points). The primary positive-recovery objective was met as a point estimate on this drive. The remaining matched-source gap is 17.86 points. The next checks are a paired 100-frame block interval with 50/200-frame sensitivity and refits for the other three drive rotations. Those drives contributed to development. [Kaggle score](runs/heatmap-night-rain-2-v2/adapted-target-ap.json)

**Selection checkpoint, 7 December 2026.** The [completed development fit](runs/recovery-heatmap-v3/development-ap.json) improved equal-drive mean AP by 0.09023 points. Lock the final center-heatmap convolution (1,728 weights and 3 biases), seed 2026, drive-balanced sampling, AdamW at 0.0001, zero weight decay, and 256 updates of four frames each. Refit from the released weights on all 8,349 eligible frames of the three development drives, sampled with replacement. Score night_rain_2 once with the existing evaluator and frozen reference. The validation gain has no paired confidence interval.

**Approved 7 December 2026.** The immediate objective is positive held-out recovery under the existing Vehicle metric. On the previously examined `night_rain_2` holdout, the frozen reference is 65.01% AP. Its matched source reference is 83.39%. A3 achieved 60.85% and A4 achieved 63.42%. A positive gain over frozen and closure of the full 18.37-point gap are distinct outcomes. [Verified results](runs/adapted-night-rain-2/summary.json)

## 1. Freeze the development split

Use only `dusk_clear_0`, `night_rain_0` and `night_rain_1` for diagnosis and selection. Sort eligible original frame IDs within each drive. Reserve the final 20% (rounded up) as a contiguous validation segment. Exclude training IDs within 100 original frame numbers before the first validation ID to reduce temporal leakage. This is a frame-ID buffer. Scene content can still recur. Write train, buffer and validation IDs to a private manifest and retain its hash alongside subsequent runs. Check drive membership, disjointness and file signatures before optimization.

The original A3/A4 fits used all three development drives. Their scores on the new validation windows would include training exposure. Any model used for selection must restart from the released checkpoint and sample exclusively from the new training IDs. The already inspected held-out results motivated this follow-up, so describe its evaluation on night_rain_2 as exploratory.

## 2. Diagnose errors before training

Run [the diagnostic notebook](notebooks/cmht_recovery_diagnostics.ipynb) on Kaggle CPU, Internet off, with only `izhannasir/dsert-cmht-frozen-target-predictions` v4 mounted. It reads the cached predictions and proposals for the three development drives, applies the original Vehicle and region masks, and verifies full-drive GT and proposal-hit counts against the frozen scoring receipt.

For validation frames, compute class-agnostic top-100 proposal coverage at 0.50 upright 3D IoU. Assign final Vehicle detections to eligible labels in descending score order, with at most one match per detection and label. For missed labels, distinguish absent proposal coverage, assignment conflicts, nearby final boxes with IoU from 0.10 to below 0.50, and covered labels with no nearby final Vehicle detection. Count unmatched predictions, including those with confidence at least 0.50. Split label diagnostics into 0–20, 20–40 and 40–70 m. This assignment is for error analysis. Waymo AP remains the outcome used for selection.

Publish `recovery-split.json` and `recovery-diagnostics.json`. Inspect representative validation scenes from the largest error groups on Kaggle before choosing a branch. A missing final Vehicle box can reflect class, filtering, or regression errors. Establish which explanation is supported by reviewing boxes and scores before attributing a cause.

## 3. Choose and train a controlled candidate

Compare uncovered misses to covered misses per drive, using proportions of eligible labels and giving equal weight to each drive. If uncovered misses are larger on average and on at least two drives, prioritize the proposal experiment. Otherwise prioritize the refinement experiment. If there are too few misses to distinguish the groups or they conflict with visual evidence, record the ambiguity and compare one candidate from each branch. Record the branch decision before inspecting any new holdout predictions.

| Branch | Controlled experiment | Evidence to retain |
|---|---|---|
| Proposal generation | Start with the final center-heatmap output convolution of the existing dense head. Update its weights and bias only, freeze the feature extractor and ROI head, and verify the active parameter names, finite gradients and frozen buffers. Start at learning rate 0.0001 with the original sampler and update budget. | Official AP plus top-100 proposal recall and high-confidence false positives. An increase in recall alone does not satisfy the recovery objective. |
| Proposed geometry follow-up | Compare the completed heatmap-only recipe with direct tuning of the final heatmap, horizontal-center and vertical-center convolutions. Expected trainable counts are 1,731, 1,154 and 577 respectively, assuming the same 64-input 3-by-3 output convolutions with bias. Confirm actual tensor shapes and counts on Kaggle. Use the same checkpoint, development split, frame order, optimizer and 256 updates. | Per-drive official validation AP, mean AP gain over heatmap-only, proposal coverage, center errors and high-confidence unmatched detections. Check original LiDAR against labels on development examples to investigate coordinate or timing errors. |

Use the same inner split for the frozen reference and every candidate. Score a fixed, documented sample of training blocks as well as the full validation windows. Gains confined to training suggest poor generalization; losses on both call for checking optimization, geometry and labels before increasing capacity.

## 4. Select, refit and evaluate

Rank candidates by their equal-drive mean validation AP gain over frozen. Record all three component gains. Resolve ties by fewer trainable parameters, then fewer updates. Retain the frozen baseline if no candidate improves the validation mean. Persist the chosen modules, learning rate, update count, seed and code revision before refitting on all three development drives.

Evaluate the selected recipe once on the same 647 held-out frames using the sealed labels and official scorer. Report absolute AP, signed recovery, proposal recall and matched counts. Keep negative results. Calculate paired block-bootstrap intervals on frozen and adapted predictions when available. Apply the locked recipe to the remaining drive rotations to assess consistency, documenting that these drives informed recipe development. A genuinely independent performance claim requires a fresh external holdout.

## 5. Execution and reporting

CPU diagnostics and the existing CPU uncertainty run can proceed independently. GPU fitting follows selection of the diagnostic branch. Independent learning-rate trials can run concurrently when Kaggle grants capacity. All checkpoints, prediction pickles and large data stay on private Kaggle storage. Commit only code, manifests, small summaries and selected figures at milestones. Link verified results from the progress record and update the IEEE report after scoring.

**Implementation status.** The split generator, error attribution, range summaries, frozen receipt checks and first Kaggle CPU notebook are implemented. Synthetic checks cover missed proposals, near misses, duplicate detections, empty labels and temporal buffering. The follow-up training and its recovery score remain pending.

**First result.** Kaggle v2 completed. Uncovered misses exceeded covered misses on each drive (7 versus 1, 150 versus 0, and 43 versus 8 in the drive order above). The count rule favors the final center-heatmap convolution. Before training, inspect representative top-down box plots, particularly the night_rain_0 window with zero proposal hits. Its full-drive proposal recall was 67.22%, so the window is an unusually difficult segment. The plots show candidate and final boxes in the transformed label coordinate system; establishing a sensor-to-label alignment error would require checking underlying sensor observations. [Validation counts](runs/recovery-diagnostics-v2/summary.json)

**Branch selected after the visual review.** Recovery Diagnostics v4 saved nine representative frames. On night_rain_0, all 150 missed labels were within 40 m. The best candidate IoUs for sampled frames 3715, 4375 and 4530 were 0.033, 0.097 and 0.001. The boxes were offset, and the direction varied. On the other two drives several sampled misses were close to the 0.50 threshold. Proceed with the proposal-head experiment. It tests whether the heatmap can assign higher scores to better candidate locations. Box-regression geometry and sensor/label alignment remain alternative explanations. [Plots and measurements](runs/recovery-diagnostics-v4)

**Training configuration.** The [private development notebook](https://www.kaggle.com/code/izhannasir/cmht-recovery-heatmap) starts from the released checkpoint. It enables only the weight and bias of `lidar.dense_head.heads_list.0.hm.1`, uses drive-balanced sampling, AdamW at 0.0001 with zero weight decay, and accumulates four frames per update for 256 updates. The fixed training comparison uses the first 64 eligible training frames in each drive. It scores the frozen and candidate models on identical labels in all 1,671 validation frames. The selection result is written to `heatmap/development/development-ap.json`.

Attach the five v1 shards for dusk_clear_0 (1, 2), night_rain_0 (1, 2) and night_rain_1 (1), plus Private Checkpoint v1, CPU Detector Build v3, Frozen Target Predictions v4 and CMHT Recovery Diagnostics v4. The held-out night_rain_2 shard is excluded. Use a T4 with Internet off. The published training notebook is awaiting these private mounts.
