# Adapted held-out inference. Approval required.

Use independently restored update-256 checkpoints. Run A3 and A4
on each checkpoint's corresponding held-out drive only, once in
ascending original frame order. The roster-only launcher checks
all eight combinations and totals 17,992 predictions. It preserves
the native proposal path, original configuration, single-frame FP32,
depth-two CPU prefetch, and original sensor suppression. Prediction
outputs use a separate private root. A separate authorization file
and explicit --execute are required. Production inference and study
statistics were never invoked by the training launcher.

Budget from measured native frozen full-target wall time 1,318.33 s
for 8,996 frames. Two passes at that rate would take 43.94 minutes.
Allow six additional starts beyond two native passes, 25 s apiece
using the observed checkpoint restore startup scale, for 46.44
minutes before contingency. With 20% contingency the optimistic
estimate is about 56 minutes. At 4 effective frame-forwards/s across
17,992 frames, 8 starts at 25 s and 20% contingency, budget about
94 minutes. Proposed separate stage ceiling is 100 minutes pending
approval. Adapted inference itself was not timed. Stop on integrity,
configuration or resource failure and retain any verified outputs.

Example roster-only command:

    python runs/local-m4-production-20261206-v1/heldout.py --method A3 --drive night_rain_0
