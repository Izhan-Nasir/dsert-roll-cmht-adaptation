# Paired recovery results

Vehicle 3D AP at IoU 0.50. Differences are in AP points.

| Drive | S5 AP | Frozen AP | A3 AP | A4 AP | A3 recovery | A4 recovery | A3−A4 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| dusk_clear_0 | 86.918 | 66.440 | 63.790 | 65.552 | -2.651 | -0.889 | -1.762 |
| night_rain_0 | 86.918 | 36.943 | 39.983 | 37.421 | 3.040 | 0.478 | 2.562 |
| night_rain_1 | 86.918 | 68.140 | 66.110 | 67.386 | -2.031 | -0.755 | -1.276 |
| night_rain_2 | 86.918 | 65.015 | 61.023 | 63.047 | -3.991 | -1.967 | -2.024 |
| equal_drive_mean | 86.918 | 59.134 | 57.726 | 58.351 | -1.408 | -0.783 | -0.625 |

Primary paired percentile intervals use 1,000 draws and 100-frame target blocks.

| Drive | Frozen loss | A3 recovery [95% CI] | A4 recovery [95% CI] | A3−A4 [95% CI] | A3 gap | A4 gap | A3 recovered % [95% CI] | A4 recovered % [95% CI] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| dusk_clear_0 | 20.477 | -2.651 [-4.728, -0.778] (1000 valid) | -0.889 [-1.951, 0.095] (1000 valid) | -1.762 [-2.796, -0.789] (1000 valid) | 23.128 [8.654, 36.833] (1000 valid) | 21.366 [6.830, 35.159] (1000 valid) | -12.944 [-49.595, -3.462] (1000 valid) | -4.340 [-17.894, 0.504] (1000 valid) |
| night_rain_0 | 49.975 | 3.040 [0.323, 6.366] (1000 valid) | 0.478 [-0.704, 1.516] (1000 valid) | 2.562 [0.723, 4.993] (1000 valid) | 46.935 [30.478, 63.421] (1000 valid) | 49.497 [33.040, 65.795] (1000 valid) | 6.083 [0.705, 14.276] (1000 valid) | 0.956 [-1.499, 3.251] (1000 valid) |
| night_rain_1 | 18.777 | -2.031 [-4.177, -0.218] (1000 valid) | -0.755 [-1.746, 0.277] (1000 valid) | -1.276 [-2.812, -0.275] (1000 valid) | 20.808 [9.505, 31.626] (1000 valid) | 19.532 [7.762, 30.241] (1000 valid) | -10.814 [-37.050, -0.896] (1000 valid) | -4.018 [-14.055, 1.386] (1000 valid) |
| night_rain_2 | 21.903 | -3.991 [-5.845, -2.183] (1000 valid) | -1.967 [-2.850, -0.974] (1000 valid) | -2.024 [-3.305, -0.521] (1000 valid) | 25.894 [6.331, 47.953] (1000 valid) | 23.870 [2.884, 47.499] (1000 valid) | -18.223 [-182.249, -4.283] (1000 valid) | -8.983 [-77.361, -1.592] (1000 valid) |
| equal_drive_mean | 27.783 | -1.408 [-2.542, -0.276] (1000 valid) | -0.783 [-1.284, -0.292] (1000 valid) | -0.625 [-1.414, 0.151] (1000 valid) | 29.191 [18.296, 39.020] (1000 valid) | 28.566 [17.630, 38.482] (1000 valid) | -5.068 [-11.579, -0.962] (1000 valid) | -2.819 [-5.623, -0.955] (1000 valid) |

Ratios use the jointly resampled denominator. The equal-drive ratio divides mean recovery by mean degradation. Reporting a ratio requires positive original degradation and a wholly positive degradation interval.

| Drive | Eligible GT | Frozen detections | A3 detections | A4 detections | Top-100 proposal recall (all methods) |
| --- | ---: | ---: | ---: | ---: | ---: |
| dusk_clear_0 | 1694 | 33531 | 33535 | 33544 | 76.505% (1296/1694) |
| night_rain_0 | 2892 | 30282 | 30085 | 30235 | 67.220% (1944/2892) |
| night_rain_1 | 1542 | 14305 | 14337 | 14327 | 86.122% (1328/1542) |
| night_rain_2 | 520 | 3374 | 3370 | 3362 | 78.077% (406/520) |

| Source or transfer contrast | AP or AP points | Paired 95% interval |
| --- | ---: | ---: |
| S5 | 86.918 | [79.217, 93.912] |
| SE | 87.223 | [79.635, 94.107] |
| SER | 83.386 | [75.430, 90.567] |
| event_loss | -0.305 | [-1.273, 0.180] |
| additional_radar_loss | 3.837 | [2.214, 5.987] |
| combined_modality_loss | 3.531 | [1.782, 5.882] |
| equal_drive_mean/matched_modality_loss | 2.572 | [1.110, 4.387] |
| equal_drive_mean/residual_loss | 25.211 | [14.124, 35.559] |
| equal_drive_mean/total_loss | 27.783 | [16.959, 38.069] |

| Target block width | Mean A3 recovery 95% CI | Mean A4 recovery 95% CI | Mean A3−A4 95% CI |
| --- | ---: | ---: | ---: |
| 50 | -2.452, -0.355 (1000 valid) | -1.239, -0.276 (1000 valid) | -1.298, 0.010 (1000 valid) |
| 100 | -2.542, -0.276 (1000 valid) | -1.284, -0.292 (1000 valid) | -1.414, 0.151 (1000 valid) |
| 200 | -2.581, -0.316 (1000 valid) | -1.300, -0.301 (1000 valid) | -1.433, 0.174 (1000 valid) |

| Omitted unit | Number tested | Mean A3 recovery range | Mean A4 recovery range | Mean A3−A4 range |
| --- | ---: | ---: | ---: | ---: |
| source | 22 | -1.408–-1.408 | -0.783–-0.783 | -0.625–-0.625 |
| 50 | 253 | -1.576–-1.176 | -0.867–-0.646 | -0.771–-0.526 |
| 100 | 167 | -1.684–-1.175 | -0.903–-0.646 | -0.819–-0.513 |
| 200 | 129 | -1.823–-1.175 | -0.902–-0.646 | -0.962–-0.457 |

| Method | Trainable parameters | Training process min | Fresh restore min | Held-out inference min |
| --- | ---: | ---: | ---: | ---: |
| A3 | 73,728 | 29.03 | 1.66 | 24.80 |
| A4 | 3,072 | 29.26 | 1.67 | 28.56 |
