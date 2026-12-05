# Proposed suppression implementation and verification

The default overlay delegates through the released model factory. The two
experimental flags are false by default and fail closed if enabled until
their implementation and tests receive separate approval.

## Event suppression

The source dataset's DSERTTrainingDataset.get_images_and_params maps
camera_0 to RGB_L, camera_1 to Thermal_L, and camera_2 to Event_L. It
rewrites the left event path to VOXEL_L and opens the voxel archive.
Implement an opt-in data path that does not open left event files, while
retaining three ordered slot identities. Keep default decoding, camera
calibration and all other transforms on the upstream path.

In the enabled forward, bypass camera.event_backbone. In the shared
VoxelWithPointProjectionV2.forward camera loop, handle camera_2 before
the projector, feature lookup and DeformTransLayer. Append the
existing zero-initialized per-camera tensor of shape (N, Cmid), then
continue. This retains the exact event position in the (N, K, Cmid)
stack after the other cameras' attention and before cam_attn and
flattening. The released CameraChannelAttention averages over voxel and
channel axes, applies the sigmoid MLP, and multiplies the camera slices.
Preserve that gate and its three inputs. Assert camera_2 is exactly zero
both on entry to and on exit from the gate.

LoGoHead.get_point_voxel_features calls crossattention_head at x_conv3,
the first configured feature location, and passes x_conv4 without this
camera fusion. LoGoHead.forward also has crossattention_pointhead for
ROI density queries, disabled in the released config. Cover both fusion
instances with narrowly scoped fixtures, without turning on density
queries for reported source measurements. Assert that RGB and thermal
still execute, all three slot identities persist, event files stay
unopened, the event encoder and per-event attention are never called,
and first-stage proposals retain ordered class IDs and box/score parity
against the same full-modality source input. Assert the proposal boundary
directly at CenterHead's rois, roi_scores, and roi_labels.

## Radar suppression

DSERTTrainingDataset.get_infos_and_points currently opens radar NPY,
transforms its points via Thermal_L into Livox coordinates, substitutes
a point at x=50 for empty input, and appends a point at x=10. Bypass the
radar read and transformation entirely for the opt-in path. An absent
radar stream must not enter DynamicMeanVFERadar via either sentinel.
Preserve the independent LiDAR sentinel behavior.

Audit two radar contribution paths. Backbone2D_radar writes fused
spatial_features_2d before CenterHead, and LidarRadarUnion consumes
radar sparse feature keys for the downstream multi-scale ROI path.
Propose bypassing the radar VFE, sparse backbone, BEV and radar 2D
computation on absent data. At both fusion interfaces preserve the
released projections and channel contracts, with exact zeros on radar
channels and no radar-only sparse sites. Inspect and test zero/empty
tensor construction for both branches before fixing the intervention
implementation. Simply filling points_radar with zeros, or removing
LidarRadarUnion's projection, would test a different condition.

Assert no radar file opens, no radar branch execution and no radar
sentinels or radar-only coordinates entering either fusion path. Verify
finite output and record proposal differences. Proposal equality is
not a radar acceptance gate because radar contributes to stage one.
Apply the identical event-and-radar-disabled condition to the approved
matched SER source control and the three radar-unusable night drives.
Use event-only suppression for the approved dusk condition. The control
runs, missing-sensor fixtures, and any code to enable these interventions
await separate approval.
