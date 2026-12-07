# Proposed A5 supervision correction

| Training drive | Prior native positive rows | Corrected positive rows |
| --- | ---: | ---: |
| dusk_clear_0 | 2,635 | 2,430 |
| night_rain_1 | 4,134 | 3,646 |
| night_rain_2 | 999 | 894 |

Continuous XY coordinates must be in the half-open native map before
integer conversion. A partially intersecting cuboid is eligible only
when its center is inside. One GT owns each shared regression cell,
chosen by distance to its center, with original annotation order as
the exact tie-break. The three original post-clamp collisions did not
survive removal of out-of-map centers. Native Gaussian and box coding
remain in use. Fractional XY offsets are restored at the high edge,
where the native clamp would otherwise change a valid center.

Vehicle and Pedestrian remain supervised. The Bike channel is excluded
from the native focal calculation, including its positive denominator.
The output dimensions and checkpoint remain unchanged. The 28
in-region BicycleRider annotations occur in night_rain_1 and remain
unmapped. The existing converter cannot establish geometry or taxonomy
compatibility for relabeling them. Predicted Bike proposals are excluded
from ROI training. This leaves the shared regression and feature weights
free to change with supported supervision.

An empty proposal set retains the dense loss. Valid proposals with empty
annotations are a background-only ROI case under the candidate policy.
A skipped ROI term contributes zero to the four-exposure average.
An entirely skipped accumulation group leaves ROI gradients absent,
so AdamW does not advance their state.

The candidate still treats unlabelled supported-class locations as
background. This includes cells near partially visible excluded objects
and near unsupported annotations. Complete Vehicle coverage is unverified.
Before production, review an ignore mask around known excluded footprints
and restrict negative sampling to verified annotation support. Do not treat
Bike masking alone as a resolution. Approve the loss and sampling policy
and issue separate GPU authorization before running the diagnostic.

The CPU head fixture covers target boundaries, collision selection,
heatmap construction, XY reconstruction, all-invalid targets, masked
Bike gradients, native ROI losses, and frozen state. Mixed loss terms
use the same four-exposure scale. Actual native ROI sampling with empty
and valid proposal exposures remains to be checked on the detector.

RTX 3080 preflight reported 10,240 MiB total, 1,704 MiB used and
8,350 MiB free. This failed the 9,000 MiB guard. The eight-update,
41-forward diagnostic stays gated at five minutes. There are no A5 GPU
memory or throughput measurements. The learning test budget remains
conditional on the diagnostic; the nested validation design is retained
in the original A5 plan.
