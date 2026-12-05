# First actions and the path to the paper

**Your starting milestone is a real source-frame forward.** Recover the audited manifests, verify the legacy runtime, load the pinned checkpoint and exercise the detector on a single frame. You own each subsequent stage below. Use fresh notebook slugs and run IDs so you can resume your work independently of Izhan’s sessions.

### Evaluator checks for your first milestone

Read the pinned evaluator linked from the [evidence register](../PROGRESS.md). Prepare the following synthetic Vehicle cases in your checkout. Once the pinned Waymo ops load in Kaggle, compare the observed outputs with your expectations and save a small pass/fail record alongside the real-frame smoke result.

| Fixture | Expected observation |
|---|---|
| One eligible Vehicle and an identical high-score prediction | One match and full AP under the evaluator’s reporting scale. Record the raw scale and its AP-point conversion. |
| One eligible GT and empty predictions; independently, zero eligible GT | AP zero in the first case, explicit unestimable status in the second. |
| Centers exactly at each angle or radius boundary and just beyond | Inclusive mask keeps boundary boxes, removes boxes outside, identically for GT and predictions. |
| Two eligible boxes with different point density or original difficulty | Both survive the common difficulty rule. Keep their original metadata available for audit. |
| A repeated bootstrap block and a frame with zero predictions | Distinct evaluator IDs for duplicate occurrences. The empty prediction frame retains its GT. |

Record the exact invocation, branch/commit, expected and observed values and unresolved discrepancies. Resolve any discrepancy against the evaluator implementation before using its AP for a study claim.

### What happens after the handover

1. **Environment preflight.** Pin the detector at `158d3e1dce94ce804405ffbc2291351231431541`. Check the release’s Python 3.6, Torch 1.10.0+cu111, CUDA 11.1, spconv-cu111, mmcv-full 1.4.0 and Waymo TF op requirements against Kaggle. The upstream build compiles al3d_utils, al3d_det and deformable attention. Its final import check alone cannot validate CUDA kernels or the evaluator. Inventory wheel availability and toolkit/compiler compatibility before requesting a long build. [Pinned installation instructions](https://github.com/Chohoonhee/DSERT-RoLL-3DOD/blob/158d3e1dce94ce804405ffbc2291351231431541/README.md) · [Build helper](https://github.com/Chohoonhee/DSERT-RoLL-3DOD/blob/158d3e1dce94ce804405ffbc2291351231431541/setup_py.sh)
2. **Real-frame smoke and conversion.** Verify the full checkpoint digest, inventory its top-level keys and show matched/missing/unexpected parameters by proposal network, each backbone, fusion and ROI refinement. Run the unmodified model on one real source frame in FP32. Compare the overlay defaults on identical inputs. Run small examples on all four target drives. Check axis direction, units, box center/yaw, ground height, point fields, calibration and reprojections. Exercise the evaluator fixtures. Use one frame per forward because the camera gate averages over voxel rows.
3. **Suppression checks.** Preserve all three camera slots. Event is camera_2. Skip its file reads, encoder and attention, and zero its feature slice after attention and before gating/concatenation. Check exact zeros before and after the gate, active x_conv3 ROI fusion and the optional density-query path. Event suppression should preserve stage-1 proposals on identical source inputs. Radar contributes to stage 1. Verify its suppression upstream of proposals, bypass file reads and audit sentinel behavior; stage-1 outputs can change. Use matched SER on source.
4. **Bulk inputs and primary result.** With design/compute approval, reprice shards, check quota and run bounded private producers. Freeze frame IDs, config, rules and evaluator. Run three source states on 352 frames and one matched state per eligible target frame (8,996 total). Seal predictions, proposal recall, exclusions, counts, AP and uncertainty in a versioned record before the first backward pass. An unexpected or negative drop is a reportable outcome after checks pass.
5. **Adaptation and recovery.** After sealing degradation, smoke-test the two update rules and measure memory and time. Obtain the eight-fit budget approval. Save recoverable chunks, proposed every 64 updates, with parameter deltas, optimizer, RNG, sampler position and inputs. Restore-test a chunk in a fresh private session. Evaluate only the held-out drive for each fit.
6. **Paper and reproducibility.** Use the audit for the sensor/coverage table and geometry figure. Put the frozen contrasts in the primary results panel and held-out recovery in a separate panel. Include per-drive intervals, usable GT counts, trainable parameters and compute. Choose one time-based frame per drive plus proposal/refinement failure examples using the prespecified rule. Keep raw imagery private unless cleared. Document one checkpoint, the small source pilot, four confounded target drives and one training seed in limitations.

### Budget and stopping decisions

| Finished milestone | Evidence you should be able to reopen in a fresh session |
|---|---|
| Inputs and environment | Pinned source and target manifests, exclusion reasons, verified weight hash, environment inventory, real-frame forward, suppression traces, evaluator fixtures and projection checks. |
| Frozen measurement | Predictions and GT keyed by original frame ID, three source AP values, four target AP values, proposal recall, counts, signed drops and intervals. Seal this version before fitting. |
| Adaptation | Four held-out folds for each method, matched frozen frame IDs, parameter counts, actual compute, training states, paired prediction records and per-drive recoveries with intervals. |
| Final analysis and paper | Rebuild figures and both results panels from sealed outputs. Check every number against its run ID. Archive the paper, analysis code, failure cases and a recovery manifest linking each artifact to its private version or Git commit. |

Estimate frozen compute from 10,052 frame-forwards and measured seconds per frame in the relevant sensor states. Budget held-out adapted inference separately (2 × 8,996 frame-forwards). Proposed training is 8 × 256 updates × 4 frames. Add setup, I/O and 20% contingency. Use CPU for downloads and records; measure actual assigned GPUs with FP32 detector inference. Compare independent shards on multiple devices only after verifying equivalent predictions. A GPU arithmetic smoke is insufficient to rank detector throughput.

Before a long build/run or bulk acquisition, present the measured resource estimate and ask Izhan. Escalate changes to the scientific design, manual UI assistance, or deletion/overwrite of persisted results. A failed small check should yield the exact command, error, resource use and affected files. Time-box a diagnostic retry and present repair options if it still fails. Every production run needs a unique ID, both code revisions, resolved config, input versions and hashes, original frame IDs, seed, hardware/software, timings and pass/fail outcome. Keep signed URLs and credentials out of logs. [Detailed milestone gates](../DECISIONS.md)
