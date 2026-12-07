# First bounded GPU diagnostic

Ran with the scoped supervision approval, a 7,500 MiB free-VRAM
guard, and the 295-second timeout plus 5-second kill allowance.
The checkpoint and initial three-frame prediction parity gate passed.
Execution halted during the first dense-only training exposure, before
backward or any optimizer update. Phase II and fresh-process recovery
were not reached.

The exact exception was `ValueError: Event contribution is not exactly zero`.
The reused A3/A4 checker requires the ROI camera-gate hook to emit two
zero counts. A5 Phase I does not execute ROI, so those fields are absent.
The event-backbone call check had already passed. This is a phase-inappropriate
instrumentation requirement rather than observed nonzero event activity.
The smallest follow-up is to assert absence of the ROI hook in dense-only
episodes, and retain both exact-zero assertions whenever ROI executes,
including distinguishing a skipped ROI because there are no real proposals.
Keep camera/radar checks and strict parity. No retry was run.

Elapsed process time was 30.44 seconds, host peak RSS 8,392,140 KiB and
peak sampled total device use 4,753 MiB. No synchronized training or
PyTorch peak receipt completed. The saved baseline contains the fixed
frame proposal counts at IoU 0.25, 0.50 and 0.70 and matched localization.
No after-update measurements exist.

## Production negative-supervision proposal

The training-only audit identified 28 BicycleRider labels on 28 night 1
frames, with median published xyz scales 1.826, 0.786, 1.781 m.
Those dimensions alone do not establish equivalence to the source Bike
class. Keep them unmapped. Supported-class focal negatives can still
occur inside their projected cuboids and near out-of-range retained
footprints. Class-agnostic ROI background candidates can also cover such
objects even when predicted as Vehicle or Pedestrian.

Propose suppressing negative focal supervision around known excluded
footprints rasterized to the native grid and overlapping ROI negatives
before background sampling. Preserve valid supported positive ownership.
Predeclare a dilation and ROI overlap threshold, then audit how many
negatives and supported positives each rule touches. Outside those
footprints, restrict background supervision to areas with verified
annotation coverage. The scoring region does not establish that coverage.
If no verified training support is available, review positive-only or
partially supervised training separately with a collapse check.
No new policy was enabled. The next tiny-set budget is deferred until the
bounded diagnostic succeeds and yields measured update times.
