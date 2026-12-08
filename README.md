# DSERT-RoLL to CMHT

The [approved recovery plan](RECOVERY_IMPLEMENTATION_PLAN.md) covers error diagnosis, blocked validation and the next controlled adaptation experiments.

On Night rain 2, updating 1,731 center-heatmap parameters raised Vehicle AP from 65.01% to 65.53%. The [held-out score](runs/heatmap-night-rain-2-v2/adapted-target-ap.json), [IEEE report](reports/ieee/dsert-cmht.pdf) and [editable manuscript](reports/ieee/dsert-cmht.tex) document the comparison with the two earlier ROI adaptations.

Follow the [step-by-step implementation plan](IMPLEMENTATION_PLAN.md) from input verification through frozen evaluation, adaptation and the final paper.

This study measures cross-dataset degradation of a frozen multimodal 3D detector before evaluating parameter-efficient adaptation. The [proposal](DECISIONS.md), [progress record](PROGRESS.md) and [run evidence](runs/) give the current state.

## Recover the project

The [intake notebook](notebooks/dsert_cmht_intake.ipynb) and [source-check notebook](notebooks/dsert_cmht_source_check.ipynb) preserve the code cells from Kaggle producer v1 and consumer v4. The consumer reads the producer's private manifest and verifies its SHA-256. The runnable notebooks on Kaggle retain their version history and private outputs. [Verified source-check v4](https://www.kaggle.com/code/izhannasir/dsert-cmht-source-check-20261205?scriptVersionId=378536505)

At each milestone, commit and push the reviewed code, notebooks, small evidence and updated notes to this repository. Generate a self-contained notebook from the pushed revision with `python scripts/build_progress_notebook.py HEAD` and save it as a new version of the private Kaggle progress notebook with CPU, internet off and Save & Run All. Verify completion, the commit, archive SHA-256 and file list. Each snapshot contains a restorable ZIP plus `snapshot.json`. Treat the last verified saved version as the recovery point. [Kaggle progress snapshots](https://www.kaggle.com/code/izhannasir/dsert-cmht-progress-snapshots)

Datasets, checkpoints and large outputs stay on Kaggle. Training and evaluation save private, versioned chunks with their own manifests. Their run records identify the producer versions and hashes needed to resume.

## Compute

Use CPU for network and archive work. For detector work request an explicit GPU shape, verify the assigned devices in the run, and select by measured FP32 throughput on the pinned sparse-convolution and deformable-attention workload. Record GPU count, per-device memory, software versions, peak memory and speed. Distribute independent inference shards across devices only after checking equivalence. Long runs require the collaborator's approval. [Kaggle accelerator IDs](https://github.com/Kaggle/kaggle-cli/blob/main/docs/kernels.md)
