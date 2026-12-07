# Read-only recovery and reproduction guide

Use Ubuntu 24.04 on the approved private WSL2 host. Run commands from the
repository root. Place data, pretrained weights, prediction files and
checkpoint chunks under the original private roots listed in each run
receipt. Preserve 17 target exclusions and each original frame identity.
On another machine, provide those inputs and the exact Python/native
operator artifacts before attempting historical execution.

| Milestone | Verified inputs and commands |
| --- | --- |
| Environment | [Build/restore record](../runs/local-detector-build-v2/README.md). Use its `restore.sh` and `verify-all.sh` with the original private archive and arguments in that record. Verify `archive-sha256.txt`, `conda-explicit.txt`, `installed-constraints.txt` and `operators.log`. Python 3.6.15, CUDA 11.1.1, PyTorch 1.10.0+cu111, spconv-cu111 2.1.25, torch_scatter 2.0.9 and Waymo Open Dataset 1.3.1 are pinned. |
| Source/CMHT scan and conversion | [Source and shard plan](../runs/local-source-annotation-contract-20261206-v1/README.md), [CMHT audit](cmht-m1-audit.md), and [bulk evidence](../runs/local-bulk-acquisition-20261206-v1/concurrency-results.md). Use the exact bulk receipts and `verify_population.py` from that run. The prior transfer has unmetered historical redirect bytes. |
| M3 frozen | [M3 seal and verification](../runs/local-m3-reconciliation-20261206-v1/README.md). The sealed implementation copies and historical failures document native shared-stage v1. S5–SE proposal equality was constructed by reuse. Independent full-forward compatibility failures remain recorded. |
| M4 training | [Eight-fit training record](../runs/local-m4-production-20261206-v1/README.md) and [recipe](../runs/local-bulk-acquisition-20261206-v1/adaptation-recipe.md). Recorded launch is `run.sh`. See the paired fold schedule digests and all restore receipts in `summary.json`. Each fit starts from the released checkpoint. |
| Adapted inference | [Held-out record](../runs/local-m4-heldout-20261206-v1/README.md). Use its bounded `run.sh` and approved checkpoint preflight. Use only update 256. Preserve the 682 strict proposal coordinate misses and the intact counts, order, scores and recall. |
| Recovery | [Recovery command and identities](../runs/local-m4-recovery-final-20261206-v1/README.md). Native Waymo 3D Vehicle AP, IoU 0.50, with sealed M3 source and frozen target draws, seed 2026 and paired 50/100/200-frame block sensitivity. |
| M5 | Run `python3 runs/local-m5-final-20261206-v1/verify.py NEW_VERIFICATION.json`. Source `runs/local-detector-build-v2/environment.sh`, hide CUDA and run `"$LEGACY_ENV/bin/python" runs/local-m5-final-20261206-v1/qualitative.py NEW_PRIVATE_FIGURE_DIRECTORY NEW_SUMMARY.json`. `panels.py` takes sealed `results.json` and a new output directory. |

Historical execution remains approval-gated. Verify archives in a separate
process with `sha256sum -c SHA256SUMS` from each seal directory. The local
study commit is a code and small-evidence package. The private stores are
required to reopen full experimental artifacts.
