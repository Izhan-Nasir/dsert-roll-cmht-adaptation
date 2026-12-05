# Proposals requiring separate approval

## Frozen-label range acquisition

The four recovered manifests identify 8,996 eligible JSON members:
2,659,144 compressed bytes and 7,917,352 uncompressed bytes. Their
serialization deliberately excludes local offsets. No extra network
acquisition occurred during the target runs. Consequently exact range
counts and gap bytes cannot be measured from the retained receipts.

After approval, fetch only each archive's EOCD and central directory
first. Require the prior container sizes and all four reproduced manifest
digests. Export ZipInfo local header offsets and the central-directory
offset to a private index. Feed those offsets and frozen eligible IDs
to scripts/plan_cmht_label_ranges.py. The planner verifies member CRC,
compressed/uncompressed size and name against the frozen manifest,
calculates each local span from the next header, then groups spans
separated by at most 8 KiB, with a 1 MiB maximum group. Before fetching
members, sum exact spans, intervening gaps and measured index reads.
Reject malformed spans and any grouping beyond the budget.

Propose an index-only gate with a 32 MB response-body ceiling. The
previous 29.90 MB included all four directory reads and twelve frames.
Then propose at most 128 MB total including index and gaps, 128 MB
working storage, two requests in flight and a 20-minute extraction
ceiling. At most 8,996 payload ranges are possible before grouping;
an ideal clustered layout would need roughly one or a few per drive.
The 8 KiB inter-member gap rule bounds merge overhead to about 73.7 MB,
while local headers/padding and indices still count against the cap.
Exact counts, total bytes and timing are an output of the index-only
gate. If typical two-worker range latency is 1–2 seconds, 300 groups
would take about 2.5–5 minutes plus transfer and index time; thousands
would exceed the initial time cap. Do not proceed on that estimate
when the exact plan exceeds the ceiling.

Require HTTP 206, Content-Range equality and a bounded streamed read.
Parse actual local-header lengths inside each fetched span, verify
name and method, extract only approved JSON entries, check exact
unpacked size and CRC, and record SHA-256. Never write intervening
payloads to disk. Bound decompression per manifest and emit receipts
for every original eligible ID. Store labels privately and run
scripts/cmht_label_orientation_audit.py. It reports per-drive classes,
inside/outside-region counts, ranges and azimuths, empty in-region
Vehicle-GT frames, original orientation distributions and yaw-only
corner displacement without changing the frozen IDs.

## Scientific decisions

- **Doppler.** CMHT's primary paper calls the fourth PCD field velocity;
  the extracted dusk header calls it vr. The pinned source loader takes
  its released NumPy doppler field directly. Neither conversion path
  resolves the sign or scale equivalence of the released fields. Keep
  dusk as released and the three night drives radar-off. Propose
  validating units and approach/recede sign against publisher-exporter
  specifications or independently tracked signed radial motion with
  reliable timing, holding the smoke result diagnostic. No empirical
  sign flip, scaling or second spatial translation is justified.
- **Time.** The CMHT paper explains host-clock timing and nominal 10 Hz
  capture. It does not explicitly confirm units of extracted integer
  ticks. Dusk 100-tick median is consistent with milliseconds but
  insufficient proof. Night README files and archive indices contain
  no usable extracted timing. A separately authorized author-bag lookup
  would require a verified one-to-one extracted-ID join. Rewritten MCAP
  timing does not establish original time. Until then keep book-keeping
  in native ticks.
- **Bootstrap.** If an original night time join is infeasible, consider
  contiguous 100-eligible-frame blocks in sorted original frame order,
  with 50- and 200-frame sensitivity, split at known recording breaks
  and report how missing/excluded IDs are handled. These are frame-count
  blocks, not seconds. Pair each resampling draw across frozen and
  adapted predictions, preserve drive splits and give duplicates
  distinct evaluator IDs. Scientific approval is required before
  changing the ten-second contract.
- **Tilt.** First get per-drive tilt counts and displacement distributions.
  Candidates for review include retaining yaw-only boxes with a marked
  tilt sensitivity analysis, defining a preregistered high-displacement
  exclusion with paired denominators, or evaluating a full-rotation
  diagnostic independently from the pinned Waymo metric. Do not choose
  a treatment from twelve frames.
- **Annotation support.** The sample shows thermal clipping and some
  forward visible objects without in-region labels. Labels inside and
  outside the mask can be tallied across all 8,996 frames with the label
  audit. Consistent visibility or completeness requires separate
  coverage/occlusion review and imagery checks. Keep ±35 degrees and
  70 m provisional without narrowing it.

Sources: [CMHT publication](https://pmc.ncbi.nlm.nih.gov/articles/PMC12175244/),
[original release](https://doi.org/10.20383/103.01024),
[pinned DSERT dataset loader](https://github.com/Chohoonhee/DSERT-RoLL-3DOD/blob/158d3e1dce94ce804405ffbc2291351231431541/detection/al3d_det/datasets/dsert/dsert_dataset.py).

## Later throughput test

After approval, compare a persistent model process with the current
independent-process baseline. Preload the same checkpoint once, run serial
one-frame forwards with opt-in bounded prefetch of the already approved
private files, and separate cold start, CPU input preparation, transfer
and synchronized forward timing. Keep transforms, precision, gate
batch semantics and ordered outputs fixed. Compare full-precision
proposals and detections against the baseline tolerances. Bound prefetch
to two prepared samples initially, record RAM and queue depth, and test
pinned-memory asynchronous copies only in a separately measured variant.
No additional detector forwards were used for this proposal.
