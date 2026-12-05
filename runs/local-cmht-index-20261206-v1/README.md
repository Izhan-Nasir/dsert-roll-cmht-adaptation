# CMHT label index-only gate

The four pinned MacDrive ZIP sizes and exact HTTP ranges were verified.
The ZIP reader fetched only EOCD/ZIP64 metadata and central directories.
It opened no archive member. The aggregate was 8,623,327 response-body
bytes across 14 validated range responses (28 HTTP responses including
redirects) in 27.234 seconds, with two concurrent requests and a
32,000,000-byte shared cap. The [receipt](index-receipt.jsonl) preserves
verified ranges and status codes without signed URL queries.

The directory contained 70,973 entries including 70,927 file members.
All four manifest digests were reproduced byte-for-byte. There are
9,013 labeled IDs, 8,996 eligible and the original 17 exclusions.
The eligible members' paths, sizes, local offsets and recorded CRCs
were verified against the frozen indices. Payload CRC validation is
reserved for extraction. No labels or sensor payloads were downloaded.

The [offline comparison](plan-comparison.json) uses exact offsets.
The zero-gap recommendation is 20 requests, 3,691,619 future body
bytes, of which 2,659,144 are compressed labels and 1,032,475 are ZIP
member overhead. Peak single body is 1,048,288 bytes. Including
the completed index, the predicted cumulative total is 12,314,946 bytes.
At 512-byte gaps the 1 MiB plan needs 8 requests and 3,420 incidental
bytes; at 8 KiB it needs 6 and 5,721. Since the zero-gap plan is short,
prefer it. Individual requests would need 8,996 ranges for the same
zero-gap body total.

The [storage estimate](storage-estimate.json) counts ext4 block
rounding: about 36.85 MB for individual labels plus 13.01 MB for the
existing indices and private plan, before journals and directories.
Two concurrent group bodies require about 2.10 MB in memory. The prior
128 MB caps are sufficient. The smaller request and command are in
[next approval](next-approval.md). Do not run them without approval.

Validated the extractor on synthetic stored/deflate archives with and
without data descriptors, including CRC rejection. Ran the throughput
script only in its no-model dry-plan mode. The directory and exact
label-offset plan remain private; only summary receipts are proposed
for Git.

Proposed local commit message: `Record verified DSERT-CMHT smoke tests and label index plan`. The reviewed list is a proposal only; the Git index was untouched.
