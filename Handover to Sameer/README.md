# Sameer’s handover · DSERT-RoLL to CMHT

**Sameer, this is your starting point for running the entire study independently.** You own the path from the audited inputs through the detector build, frozen evaluation, adaptation, analysis and paper. You can carry it out in your own checkout and private Kaggle notebooks while Izhan pursues the same project separately.

**State at handover, 5 December 2026.** The pilot selection, source-host checks, private manifest recovery and small audit of all four target drives are complete. The first open milestone is to load the released checkpoint and get a verified FP32 forward on a real source frame inside Kaggle. The project is about 20% complete by estimated effort. All performance results remain open.

**What you are trying to deliver.** First measure how much a frozen five-sensor 3D detector loses when applied to each CMHT drive, using the same scoring rules on both domains. Then measure how much of that loss each adaptation method recovers on a drive excluded from training. Your final package should let a reader trace each reported AP difference back to the exact checkpoint, frame IDs, predictions and evaluator.

| Read in order | What you should be able to do afterward |
|---|---|
| [Study design](01-study-design.md) | Explain the comparison, implement the same metric across domains, and identify which conclusions the four drives support. |
| [Data and Kaggle](02-data-and-kaggle.md) | Identify the exact releases, recover the verified manifest, and budget a private Kaggle job. |
| [Progress and evidence](03-progress-and-evidence.md) | Distinguish observed results, approved decisions, and technical assumptions that still need tests. |
| [Execution from audit to paper](04-execution-and-parallel-work.md) | Run every remaining milestone yourself and recognize the evidence required to finish each one. |

### Get the same working materials

From a fresh terminal, clone the small study repository and start a branch. The handover was prepared from audit revision `6d0c6b8940e0ad5c20eb07bcb03d62b0d6cd0431` plus the subsequent approval of radar handling and frame eligibility. The clone includes the project brief, recorded decisions, logs, small JSON evidence, scripts and notebook source.

```sh
git clone https://github.com/Izhan-Nasir/dsert-roll-cmht-adaptation.git
cd dsert-roll-cmht-adaptation
git switch -c sameer/full-study
```

Keep the whole checkout so the relative links work. The [original brief](../Agent_context_purpose_and_restrictions.md) gives the scientific restrictions and open questions. The [full proposal](../DECISIONS.md) gives the rationale and the [evidence register](../PROGRESS.md) links to individual upstream code paths. Read the detector paper alongside the config, particularly Figure 4, §5 and Tables 3–4. Izhan’s reference PDF is accessible via the authors’ project page. The CMHT paper explains acquisition, timing, annotation and calibration. [DSERT-RoLL paper and project](https://jeongyh98.github.io/dsert-roll/) · [CMHT data paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC12175244/)

For your first session, record the checkout revision with `git rev-parse HEAD`, recover or regenerate the small manifests using the data guide, then begin the environment preflight. Keep your notebook versions, run IDs and Git history under destinations you control. The data guide includes a route from public sources if Izhan’s private outputs are inaccessible. All large transfers stay inside Kaggle.
