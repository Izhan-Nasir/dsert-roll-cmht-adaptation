# CMHT small-sample audit

Private Kaggle CPU version 2 audited the original archive directories and decoded the first, middle and last labeled frame of each drive. All twelve sample IDs had readable inputs. No model was run. [Private audit and full-size overlays](https://www.kaggle.com/code/izhannasir/dsert-cmht-m1-data-audit?scriptVersionId=378546564)

| Drive | Label files | All required files by ID | Missing thermal | Finite radar points in first / middle / last sample |
|---|---:|---:|---:|---|
| dusk_clear_0 | 3377 | 3377 | 0 | 982 / 1254 / 46 |
| night_rain_0 | 3121 | 3108 | 13 | 823 / 1043 / 1183 |
| night_rain_1 | 1868 | 1864 | 4 | 405 / 1209 / 817 |
| night_rain_2 | 647 | 647 | 0 | 1101 / 1249 / 293 |

Every labeled ID has LiDAR, RGB and radar. All three night-drive README files explicitly describe unsynchronized radar and missing timestamps. Matching IDs establish file availability only. The dusk drive has monotone per-sensor timestamps. Its radar-minus-LiDAR offset ranges from −48 to +49 recorded ticks, with median −6. The authors describe radar translation as applied at recording time. The dusk radar configuration contains zero offsets. We found no separate radar configuration in the three night archives. The sampled binary headers identify the fourth radar field as vr. Its sign convention still requires validation. [CMHT data paper, sections 4.1.1 and 4.1.4](https://pmc.ncbi.nlm.nih.gov/articles/PMC12175244/)

The twelve RGB, thermal and bird’s-eye-view triplets were visually inspected. For example, night_rain_2 frame 326 places a cuboid around the car on the left of the RGB image; it grazes the thermal field of view. Several samples show no forward camera boxes. The overlays support the camera convention as a gross geometry check. They do not quantify reprojection error or establish radar timing.

The private manifests retain all 9,013 labels and mark absent files. Six proposed drive-contiguous shards contain 25,204,406,355 unpacked bytes including duplicated shared metadata. Selected frame payloads total 15,412,644,949 compressed bytes before metadata, ZIP headers and HTTP overhead. Maximum modeled producer peak is 7,999,802,573 bytes including scratch and reserve. This bounds original-member staging; measure converted output separately and reduce shard sizes before conversion if necessary. No bulk acquisition was performed.

**Decision pending.** Recommend radar as released for dusk and a shared event-and-radar-suppressed source control for the three night drives. Their temporal associations cannot be validated from this release. Recommend the 8,996 complete IDs for the primary four-input availability comparison, retaining the 17 incomplete IDs and reason codes in the audit. Freeze the same eligible IDs for zero-shot and adapted scoring. These are proposals for collaborator approval. The four folds each hold out one entire named drive and train on the other three.

[Machine-readable evidence](../runs/cmht-m1-audit/summary.json)
