# Sameer’s handover · DSERT-RoLL to CMHT

**Start here, 5 December 2026.** Izhan and Sameer are studying how much a pretrained driving detector loses when moved to another sensor suite and how much lightweight adaptation recovers. The first result the project owes is the frozen, drive-by-drive performance drop. We have audited the data needed to measure it. We have yet to run the detector. A person taking over today can work on the measurement infrastructure without waiting for model outputs.

| Read in order | What you should be able to do afterward |
|---|---|
| [Study design](01-study-design.md) | Explain the comparison, implement the same metric across domains, and identify which conclusions the four drives support. |
| [Data and Kaggle](02-data-and-kaggle.md) | Identify the exact releases, recover the verified manifest, and budget a private Kaggle job. |
| [Progress and evidence](03-progress-and-evidence.md) | Distinguish observed results, approved decisions, and technical assumptions that still need tests. |
| [Execution and parallel work](04-execution-and-parallel-work.md) | Start an independent task, verify it, and hand it back without duplicating runs. |

### Get the same working materials

From a fresh terminal, clone the small study repository and start a branch. The handover was prepared from audit revision `6d0c6b8940e0ad5c20eb07bcb03d62b0d6cd0431` plus the subsequent approval of radar handling and frame eligibility. The clone includes the project brief, recorded decisions, logs, small JSON evidence, scripts and notebook source.

```sh
git clone https://github.com/Izhan-Nasir/dsert-roll-cmht-adaptation.git
cd dsert-roll-cmht-adaptation
git switch -c sameer/evaluator-fixtures
```

Keep the whole checkout so the relative links work. The [original brief](../Agent_context_purpose_and_restrictions.md) gives the scientific restrictions and open questions. The [full proposal](../DECISIONS.md) gives the rationale and the [evidence register](../PROGRESS.md) links to individual upstream code paths. Read the detector paper alongside the config, particularly Figure 4, §5 and Tables 3–4. Izhan’s reference PDF is accessible via the authors’ project page. The CMHT paper explains acquisition, timing, annotation and calibration. [DSERT-RoLL paper and project](https://jeongyh98.github.io/dsert-roll/) · [CMHT data paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC12175244/)

Private manifests and overlays live in Izhan’s Kaggle account. A Git clone gives you their producing code and small evidence. Opening a private link depends on your own account permissions. If a link is inaccessible, record which notebook and version you need and ask Izhan about access to that artifact. Keep credentials personal. Acquire any weights you need from the original release inside your own authorized private Kaggle session. Neither the checkpoint nor large data should pass through either collaborator’s workstation.
