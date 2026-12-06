# M4 GPU feasibility

Sameer confirmed native shared-stage v1 under the documented scientific
approval process and authorized exactly one four-exposure update per
method. The companion approval is separate from the immutable M3 seal.
S5/SE proposal equality remains by construction. Historical independent
and fixed-order numerical failures remain preserved.

Both A3 and A4 loaded fresh original checkpoint instances and ran
one FP32 AdamW update at 0.0001, zero decay, with the pinned native
dense plus ROI objective. The shared schedule was dusk 2351, night
rain 2 frame 582, dusk 3936, and night rain 1 frame 1697. No
night_rain_0 frame was accessed as an exposure. The restored model
counts were 73,728 and 3,072 selected parameters. A4 exact
effective-weight initialization and pre-update prediction tolerance
checks passed. All gradients and loss components were finite and
all three effective matrices moved. At A4 initialization the input
factor gradients were exactly zero as expected, and each output
factor received a nonzero gradient. Frozen parameter and buffer
digests passed before/after and again during restoration.

Both methods preserved exact-zero event contributions before and
after gating, with the event backbone skipped. Night radar branches
were skipped and all five sparse and the dense radar contributions
were exactly zero. Dusk retained its native radar path. See summary.json
for every exposure's heatmap, localization, ROI classification,
regression and corner losses, gradient norms and effective changes.

Both checksummed chunks reopened in separate fresh processes. Their
selected tensors, optimizer step count, next exposure, frozen digest
and Torch CPU/CUDA RNG state passed. No restore executed a forward
or update. The one combined run was about 100 seconds. The reported
optimizer interval includes post-step weight and frozen-state checks.
GPU utilization is startup- and restore-inclusive, not representative
of steady production.

## Production proposal for approval

Keep the original eight serial 256-update fits, 8,192 total train
exposures, checkpoint every 64 updates, and restore-test the first
chunk of each fit. Use a fresh original checkpoint for every fit.
The conservative training ceiling is 152 minutes, including measured
preprocessing, the slowest observed exposure per method, update and
integrity checks, initialization, 5 seconds per checkpoint allowance,
a measured fresh restoration per fit and 20% contingency. A3 and A4
separate limits are 26 and 12 minutes per fit. The comparison is a
conservative planning envelope from four exposures, not a throughput
or method-speed claim. Thirty-two checkpoint payloads are about 15.4
MB in total based on the measured chunks. Recheck GPU and RAM peaks
early in each fit. The production orchestration still needs the
bounded launcher expanded to 256 updates with the chunk API.

Held-out inference and statistical evaluation are separate stages.
Prepared-input inference for 17,992 held-out forwards was estimated at
61.7–91.7 minutes on the earlier frozen benchmark. Adapted throughput
and combined evaluation remain unmeasured. Planning allowance for
statistics is 25–60 minutes, with a bounded evaluator timing gate
before launch. No production fit, study inference or scoring ran.
