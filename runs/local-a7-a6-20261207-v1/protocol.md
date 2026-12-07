# Approved CPU A7 protocol

For each validation drive among dusk_clear_0, night_rain_1 and
night_rain_2, fit on the other two. On each fitting drive, use maximum
total yaw-only 3D IoU Hungarian correspondence above or equal to 0.50
between sealed region-filtered Vehicle GT and detections on each frame.
Take the median log(GT width / predicted width) on each fitting drive
and exponentiate the equally weighted mean of those two medians.
Apply the single multiplier to width only on validation, with frozen
boxes' identities, region mask, classes, confidence and other box fields.
Do not run NMS. Score with pinned native Waymo Vehicle AP at IoU 0.50.
Evaluate the correction before opening validation GT for scoring.
Gate on at least +2.0 equal-drive AP, positive gain on at least two drives,
and at most one point loss on any drive. No sweeps.
