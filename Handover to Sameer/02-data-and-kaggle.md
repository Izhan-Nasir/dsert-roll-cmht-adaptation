# Acquire and recover inputs entirely on Kaggle

Use internet-enabled private CPU producers for downloads. Save completed shards as private notebook version outputs, attach those outputs to later consumers read-only, and validate the manifest hash inside each consumer. Only code, small metadata, logs, metrics and a few selected figures belong on the workstation. Bulk acquisition still needs approval.

| Input | Pinned source and acquisition unit | Storage and verification |
|---|---|---|
| DSERT-RoLL pilot | Hugging Face dataset `jeongyh98/DSERT-RoLL` at `a8e1162b1cc5c95e50ff2020d206af965758ddef`. Use only the existing validation manifest. | 22 sequences × 16 contiguous frames, six weather groups, 1,783 files, 2,124,538,597 raw bytes. Estimated peak with grids and scratch is 7,979,700,965 bytes. |
| Original checkpoint | Hugging Face `HoonheeCho/DSERT-RoLL-3DOD` at `04115e7b5a81a006b713c916309034ee2000c959`, file `checkpoint_epoch_20.pth`. | Stream 1,418,450,503 bytes inside Kaggle, hash while writing, and verify SHA-256 `0f248b0affdc0ff09333bd7c4cc751a2535299abb7491e8acd6340851d7dc034` before loading. Keep it owner-private and separate from shared snapshots. Only a range and release metadata have been checked. |
| CMHT | Use original extracted-drive containers on McMaster MacDrive. FRDR served ZIP prefix ranges. MacDrive served directories and individual members via ranges. | Select members by approved frame ID and active modality, include labels, calibration and provenance, and budget conversion separately. Save a versioned output and checksum manifest per shard. |

The source release has `split/val.txt` and weather/sequence subtrees. Read each sequence’s `label.pkl`, `LIDAR_LIVOX_Tilted`, `RADAR_Tilted`, `rectified_crop_RGB_L`, `rectified_THERMAL_L` and `rectified_EVENT_L`. Map the split and processed-data roots to the detector’s expected layout. Generate `VOXEL_L` in Kaggle with the upstream five-bin left-event settings. Delete disposable grids after their final consumer is verified. The existing [intake script](../scripts/kaggle_intake_probe.py) plans the pilot. A validated bulk downloader remains to be built. [Source release](https://huggingface.co/datasets/jeongyh98/DSERT-RoLL/tree/a8e1162b1cc5c95e50ff2020d206af965758ddef) · [Weight release](https://huggingface.co/HoonheeCho/DSERT-RoLL-3DOD/tree/04115e7b5a81a006b713c916309034ee2000c959)

| CMHT archive on MacDrive | Container bytes | Approved frames | Radar treatment |
|---|---:|---:|---|
| drive_dusk_clear_0.zip | 7,283,020,768 | 3,377 | Retain |
| drive_night_rain_0_bag.zip | 8,789,376,433 | 3,108 | Suppress |
| drive_night_rain_1.zip | 3,742,185,917 | 1,864 | Suppress |
| drive_night_rain_2.zip | 1,226,427,405 | 647 | Suppress |

The other night-0 file, `drive_night_rain_0.zip`, contains a ROS2 database. The four intended archives total 21,041,010,523 bytes compressed. The audit’s six-shard estimate used **all 9,013** labeled IDs and included radar files at night. Its largest estimated peak was 7,999,802,573 bytes. Reprice the approved 8,996 IDs with unused night radar omitted. Include actual converted sizes, scratch and reserve, check live free disk and aggregate private storage, and split any shard that would exceed 8,000,000,000 bytes. Retain the 17 exclusions with reason codes. Avoid staging whole archives. [MacDrive](https://macdrive.mcmaster.ca/d/2d54f23bc41f48bd9a2d/) · [FRDR record](https://doi.org/10.20383/103.01024) · [Audit code](../scripts/kaggle_cmht_audit.py)

### Start in your own Kaggle account

If the original private versions are accessible, use the recovery steps below. Otherwise the checked-in notebooks let you reconstruct the audit directly from the public releases. The following procedure uses only small notebook source files from your checkout. It has been validated in the original account; access and available quota in your account still require a check.

1. Using Kaggle MCP under your account, save the [intake notebook](../notebooks/dsert_cmht_intake.ipynb) under a new private slug with CPU, internet enabled and **Save & Run All**. Wait for completion. Read the output files `pilot_manifest.json` and `intake_probe.json` inside Kaggle. Compare the pilot byte count and digest to step 2 below as well as the 352-frame count. Record your producer slug and version.
2. Save the [source-check notebook](../notebooks/dsert_cmht_source_check.ipynb) as a new private CPU consumer and attach your own intake output. Its mount check searches for the manifest in the attached inputs first. The fallback handle embedded in the notebook points to Izhan’s original producer. Set it to your producer/version in your copy if testing that fallback. Require the expected digest from this guide in addition to the notebook’s internal hash check.
3. Run the [CMHT audit notebook](../notebooks/dsert_cmht_m1_audit.ipynb) as a separate private CPU notebook with internet enabled. It reads original MacDrive members by range. Inspect `audit.json`, the four drive manifests and the overlay sheets inside Kaggle. Compare each drive’s manifest digest and counts with the [recorded audit](../runs/cmht-m1-audit/summary.json). Only after those comparisons should you derive the approved 8,996-ID set. Investigate any mismatch before scoring.
4. Record your own producer versions and digests in your run log. Use these outputs as the inputs to your later jobs. Follow the separate source, target and checkpoint acquisition plans above when bulk acquisition is approved. These small notebooks reproduce planning and auditing; implementing the bulk producers and detector pipeline is part of the remaining project.

### Recover the existing verified outputs

1. Open the private [intake producer v1](https://www.kaggle.com/code/izhannasir/dsert-cmht-intake-check-20261205?scriptVersionId=378531250) and [verified consumer v4](https://www.kaggle.com/code/izhannasir/dsert-cmht-source-check-20261205?scriptVersionId=378536505). The latter was saved as “Run by Izhan”. Use the numeric version ID to identify it.
2. Check the mounted `pilot_manifest.json` in Kaggle. It must be 125,544 bytes and have SHA-256 `b7098079146c92ee6b8001dd1e161fc3ae31975c73cfedaf3e2a250b2b84a674`. The [consumer source](../notebooks/dsert_cmht_source_check.ipynb) shows the check.
3. MCP-only attachment previously left the input directory empty. If this recurs and Izhan approves a manual step, use **Edit → Add Input → Notebook Output**, select the intended private producer, then **Save Version → Save & Run All** on CPU. Verify the digest in the new session before spending GPU quota.
4. Get frame manifests and 12 overlay triplets from the [private CMHT audit v2](https://www.kaggle.com/code/izhannasir/dsert-cmht-m1-data-audit?scriptVersionId=378546564). Keep them inside Kaggle. If access or range reads fail, save the exact operation, response, filenames and byte counts and take options to Izhan.

For milestone recovery, push reviewed small files to GitHub. Use `python scripts/build_progress_notebook.py HEAD` on the pushed commit to generate the private CPU backup notebook. Save a new version with internet off, then compare its logged commit, ZIP SHA-256 and file list to the local revision. The ZIP contains tracked project files. Datasets, model weights and future training states have their own producer versions. [Backup procedure](../README.md) · [Progress snapshots](https://www.kaggle.com/code/izhannasir/dsert-cmht-progress-snapshots)
