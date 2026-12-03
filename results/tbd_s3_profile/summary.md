# T-BD-S3 performance profile

**POST HOC, EXPLORATORY.** Cross-fitted selection (not strictly nested); internal evidence only, not independent validation. T-BD remains the frozen primary model.

## Verification

| check | passed |
|---|---|
| full-grid rule reproduces saved T-BD selection, majority 0.5 | True |
| held-out fold blind (scrambled own rows), T-BD-S3 majority 0.5 | True |
| full-grid rule reproduces saved T-BD selection, majority 1 | True |
| held-out fold blind (scrambled own rows), T-BD-S3 majority 1 | True |
| full-grid rule reproduces saved T-BD selection, majority 1.5 | True |
| held-out fold blind (scrambled own rows), T-BD-S3 majority 1.5 | True |
| full-grid rule reproduces saved T-BD selection, majority 1.75 | True |
| held-out fold blind (scrambled own rows), T-BD-S3 majority 1.75 | True |
| full-grid rule reproduces saved T-BD selection, published 0.5 | True |
| held-out fold blind (scrambled own rows), T-BD-S3 published 0.5 | True |
| full-grid rule reproduces saved T-BD selection, published 1 | True |
| held-out fold blind (scrambled own rows), T-BD-S3 published 1 | True |
| full-grid rule reproduces saved T-BD selection, published 1.5 | True |
| held-out fold blind (scrambled own rows), T-BD-S3 published 1.5 | True |
| full-grid rule reproduces saved T-BD selection, published 1.75 | True |
| held-out fold blind (scrambled own rows), T-BD-S3 published 1.75 | True |
| T-BD-S3 majority 0.5 selection equals light_smoothing | True |
| T-BD-S3 majority 1 selection equals light_smoothing | True |
| T-BD and T-BD-S3 predictions are the frozen T-BD file (sha256 as final_evaluation) | True |
| T-BD-S3 raw scores identical to T-BD (same frame, compared to the frozen file) | True |
| truncation: smoothed scores before the cut unchanged, T-BD | True |
| truncation: alarms decided before the cut unchanged, T-BD | True |
| truncation: smoothed scores before the cut unchanged, T-BD-S3 | True |
| truncation: alarms decided before the cut unchanged, T-BD-S3 | True |
| per-second published AUC reproduces E24, T-BD | True |
| per-second published AUC reproduces E24, T-B | True |
| per-second published AUC reproduces E24, LGBM-TB | True |
| operating points reproduce saved counts and sweep step 0 (174 checks) | True |

## Window-level and per-second discrimination (threshold-free)

Raw = window scores; causal 3-window and own-smoothing = past-only means; published = per-second AUC under the published reference.

| model | scores | AUROC per-second, published pooled | AUROC window mean of folds | AUROC window pooled | AUPRC window mean of folds | AUPRC window pooled | median patient AUC, published |
|---|---|---|---|---|---|---|---|
| LGBM-TB | causal 3-window | 0.957 | 0.941 | 0.939 | 0.827 | 0.818 | 0.962 |
| LGBM-TB | causal, own 1 FA/h smoothing | 0.953 | 0.939 | 0.937 | 0.818 | 0.807 | 0.949 |
| LGBM-TB | raw | 0.951 | 0.929 | 0.926 | 0.802 | 0.799 | 0.971 |
| T-B | causal 3-window | 0.95 | 0.936 | 0.932 | 0.802 | 0.792 | 0.96 |
| T-B | causal, own 1 FA/h smoothing | 0.946 | 0.934 | 0.931 | 0.8 | 0.787 | 0.944 |
| T-B | raw | 0.941 | 0.921 | 0.916 | 0.762 | 0.757 | 0.961 |
| T-BD | causal 3-window | 0.939 | 0.929 | 0.923 | 0.792 | 0.768 | 0.948 |
| T-BD | causal, own 1 FA/h smoothing | 0.935 | 0.925 | 0.92 | 0.779 | 0.754 | 0.931 |
| T-BD | raw | 0.935 | 0.921 | 0.914 | 0.771 | 0.75 | 0.952 |
| T-BD-S3 | causal, own 1 FA/h smoothing | 0.939 | 0.929 | 0.923 | 0.792 | 0.768 | 0.948 |

## Actual cross-fitted operating points (POST HOC, EXPLORATORY: actual cross-fitted operating point)

| protocol | fa_target | model | fa_per_h | meets_target | n_detected | n_events | sensitivity | sensitivity_short | sensitivity_long | timely | timely_short | timely_long | latency_median_s | latency_q25_s | latency_q75_s | seizure_burden_annotated | seizure_burden_available | alarm_s_median | alarm_burden_s_per_h | patients_with_events_none_detected | patients_no_fa | patients_fa_gt1 | mean_smooth |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| majority | 0.5 | T-BD | 0.511 | False | 225 | 492 | 45.7 | 26.3 | 71 | 33.1 | 7.9 | 65.9 | 49 | 40 | 65 | 49.7 | 40.9 | 66 | 339.247 | 8 | 60 | 12 | 5.8 |
| majority | 0.5 | T-BD-S3 | 0.383 | True | 202 | 492 | 41.1 | 20.5 | 67.8 | 33.3 | 9 | 65 | 44.5 | 38 | 64 | 46.3 | 37.3 | 66 | 290.838 | 8 | 64 | 9 | 3 |
| majority | 0.5 | T-B | 0.438 | True | 263 | 492 | 53.5 | 32.4 | 80.8 | 37 | 8.6 | 73.8 | 49 | 40 | 63 | 55.1 | 44.8 | 66 | 370.371 | 8 | 59 | 8 | 7 |
| majority | 0.5 | LGBM-TB | 0.602 | False | 239 | 492 | 48.6 | 23 | 81.8 | 42.9 | 16.5 | 77.1 | 35 | 26.75 | 51 | 53.6 | 47.4 | 48 | 303.145 | 7 | 54 | 14 | 2.2 |
| majority | 1 | T-BD | 0.985 | True | 308 | 492 | 62.6 | 45 | 85.5 | 42.3 | 15.1 | 77.6 | 44 | 32 | 57 | 62.1 | 51.8 | 66 | 463.689 | 6 | 48 | 19 | 5.8 |
| majority | 1 | T-BD-S3 | 0.793 | True | 304 | 492 | 61.8 | 45.3 | 83.2 | 46.1 | 23.4 | 75.7 | 39 | 28 | 50 | 61 | 49.8 | 60 | 422.117 | 6 | 52 | 16 | 3 |
| majority | 1 | T-B | 1.012 | False | 320 | 492 | 65 | 46.8 | 88.8 | 44.5 | 17.6 | 79.4 | 40 | 31 | 55 | 65.2 | 55.6 | 66 | 477.582 | 6 | 45 | 21 | 6.6 |
| majority | 1 | LGBM-TB | 1.039 | False | 327 | 492 | 66.5 | 47.1 | 91.6 | 42.9 | 12.2 | 82.7 | 47 | 35 | 58 | 67.8 | 57.7 | 60 | 491.859 | 6 | 40 | 27 | 5.8 |
| majority | 1.5 | T-BD | 1.431 | True | 335 | 492 | 68.1 | 51.1 | 90.2 | 46.7 | 20.9 | 80.4 | 40 | 29 | 53 | 67.8 | 57.1 | 66 | 538.955 | 5 | 37 | 31 | 5 |
| majority | 1.5 | T-BD-S3 | 1.422 | True | 328 | 492 | 66.7 | 50.4 | 87.9 | 48.8 | 25.5 | 79 | 37 | 27 | 48 | 67.2 | 55.8 | 60 | 506.573 | 5 | 33 | 28 | 3 |
| majority | 1.5 | T-B | 1.45 | True | 359 | 492 | 73 | 57.6 | 93 | 44.5 | 21.2 | 74.8 | 37 | 28 | 48 | 73 | 63.5 | 72 | 580.472 | 5 | 37 | 31 | 5 |
| majority | 1.5 | LGBM-TB | 1.477 | True | 367 | 492 | 74.6 | 58.3 | 95.8 | 41.5 | 13.7 | 77.6 | 45 | 32 | 57 | 75.2 | 65.1 | 72 | 611.159 | 5 | 35 | 36 | 6.2 |
| majority | 1.75 | T-BD | 1.705 | True | 354 | 492 | 72 | 55.4 | 93.5 | 43.3 | 17.3 | 77.1 | 42 | 30.75 | 56.25 | 71.1 | 60.2 | 66 | 609.299 | 5 | 34 | 35 | 5.4 |
| majority | 1.75 | T-BD-S3 | 1.723 | True | 351 | 492 | 71.3 | 55.4 | 92.1 | 48.6 | 25.5 | 78.5 | 36 | 28 | 48 | 71 | 59.7 | 60 | 563.844 | 4 | 33 | 36 | 3 |
| majority | 1.75 | T-B | 1.577 | True | 365 | 492 | 74.2 | 59 | 93.9 | 43.1 | 18.3 | 75.2 | 38 | 28 | 51 | 74.1 | 64.2 | 72 | 618.926 | 5 | 34 | 33 | 6.2 |
| majority | 1.75 | LGBM-TB | 1.723 | True | 375 | 492 | 76.2 | 60.8 | 96.3 | 44.1 | 17.6 | 78.5 | 41 | 27 | 54 | 77.5 | 67.5 | 72 | 641.791 | 4 | 31 | 37 | 6.2 |
| published | 0.5 | T-BD | 0.509 | False | 212 | 330 | 64.2 | 45.9 | 80.9 | 45.2 | 15.9 | 71.7 | 41 | 34.5 | 53 | 63.7 | 54.5 | 60 | 441.971 | 4 | 55 | 14 | 5 |
| published | 0.5 | T-BD-S3 | 0.449 | True | 204 | 330 | 61.8 | 43.9 | 78 | 45.5 | 19.1 | 69.4 | 39 | 32 | 48 | 63.1 | 53.6 | 60 | 414.958 | 4 | 59 | 14 | 3 |
| published | 0.5 | T-B | 0.459 | True | 228 | 330 | 69.1 | 44.6 | 91.3 | 48.5 | 15.3 | 78.6 | 44 | 35 | 58 | 69.1 | 58.7 | 60 | 452.813 | 4 | 59 | 14 | 5.8 |
| published | 0.5 | LGBM-TB | 0.749 | False | 232 | 330 | 70.3 | 43.3 | 94.8 | 60 | 29.3 | 87.9 | 31 | 19 | 42 | 59.8 | 58.3 | 42 | 364.945 | 4 | 53 | 18 | 1.8 |
| published | 1 | T-BD | 0.938 | True | 247 | 330 | 74.8 | 54.8 | 93.1 | 49.4 | 19.1 | 76.9 | 41 | 33 | 53 | 73.6 | 64 | 72 | 582.846 | 4 | 45 | 21 | 5.8 |
| published | 1 | T-BD-S3 | 0.888 | True | 243 | 330 | 73.6 | 54.1 | 91.3 | 52.4 | 24.2 | 78 | 37 | 30 | 47 | 72.1 | 61.5 | 60 | 510.133 | 4 | 44 | 21 | 3 |
| published | 1 | T-B | 0.948 | True | 262 | 330 | 79.4 | 60.5 | 96.5 | 48.8 | 17.2 | 77.5 | 38.5 | 31 | 50 | 76.7 | 67.5 | 66 | 575.419 | 3 | 46 | 24 | 5.8 |
| published | 1 | LGBM-TB | 1.018 | False | 271 | 330 | 82.1 | 63.7 | 98.8 | 47.6 | 17.8 | 74.6 | 45 | 31 | 56 | 78.9 | 70.2 | 66 | 579.133 | 3 | 46 | 24 | 5.8 |
| published | 1.5 | T-BD | 1.597 | False | 250 | 330 | 75.8 | 55.4 | 94.2 | 49.7 | 23.6 | 73.4 | 38 | 27 | 50.25 | 73 | 65.8 | 66 | 668.198 | 4 | 35 | 31 | 6.2 |
| published | 1.5 | T-BD-S3 | 1.358 | True | 253 | 330 | 76.7 | 57.3 | 94.2 | 52.7 | 27.4 | 75.7 | 34 | 25 | 44 | 72.7 | 65.2 | 60 | 583.865 | 4 | 35 | 30 | 3 |
| published | 1.5 | T-B | 1.328 | True | 280 | 330 | 84.8 | 69.4 | 98.8 | 44.2 | 16.6 | 69.4 | 39 | 31 | 53 | 83.5 | 74.6 | 78 | 698.925 | 3 | 37 | 33 | 7 |
| published | 1.5 | LGBM-TB | 1.867 | False | 277 | 330 | 83.9 | 67.5 | 98.8 | 54.8 | 31.2 | 76.3 | 30 | 15 | 40 | 74 | 72.9 | 54 | 638.49 | 4 | 34 | 33 | 3.4 |
| published | 1.75 | T-BD | 1.597 | True | 261 | 330 | 79.1 | 61.1 | 95.4 | 49.7 | 23.6 | 73.4 | 36 | 28 | 45.5 | 77.7 | 68.1 | 72 | 715.636 | 4 | 33 | 34 | 5 |
| published | 1.75 | T-BD-S3 | 1.857 | False | 254 | 330 | 77 | 58 | 94.2 | 53.3 | 29.3 | 75.1 | 30.5 | 24 | 41.75 | 73 | 66.6 | 54 | 605.427 | 4 | 30 | 35 | 3 |
| published | 1.75 | T-B | 1.717 | True | 286 | 330 | 86.7 | 73.2 | 98.8 | 44.2 | 18.5 | 67.6 | 36 | 29 | 48 | 84.3 | 76.5 | 72 | 753.849 | 3 | 32 | 37 | 6.6 |
| published | 1.75 | LGBM-TB | 2.106 | False | 280 | 330 | 84.8 | 69.4 | 98.8 | 53.9 | 31.2 | 74.6 | 27 | 15 | 40 | 73.9 | 73.7 | 48 | 674.667 | 3 | 31 | 42 | 4.2 |

## T-BD-S3 - T-BD at the actual points (points, 95% paired patient-bootstrap CI)

| protocol | fa_target | sensitivity | short | long | timely | timely_short | timely_long | fa_per_h | latency |
|---|---|---|---|---|---|---|---|---|---|
| majority | 0.5 | -4.7 (-8.4, -1.6) | -5.8 (-11.3, -0.5) | -3.3 (-6.1, -1.2) | +0.2 (-1.2, +1.4) | +1.1 (-0.6, +2.9) | -0.9 (-3.7, +1.3) | 0.383 vs 0.511 | 0.0 s |
| majority | 1 | -0.8 (-2.7, +1.4) | +0.4 (-2.7, +4.3) | -2.3 (-4.9, -0.5) | +3.9 (+0.4, +7.2) | +8.3 (+3.5, +12.2) | -1.9 (-5.3, +0.8) | 0.793 vs 0.985 | -6.0 s |
| majority | 1.5 | -1.4 (-2.8, +0.2) | -0.7 (-2.4, +1.6) | -2.3 (-4.6, +0.6) | +2.0 (-0.8, +4.6) | +4.7 (+0.6, +8.2) | -1.4 (-4.4, +2.0) | 1.422 vs 1.431 | -6.0 s |
| majority | 1.75 | -0.6 (-2.2, +1.3) | +0.0 (-2.6, +3.3) | -1.4 (-3.4, +0.8) | +5.3 (+1.4, +9.0) | +8.3 (+3.5, +12.1) | +1.4 (-2.9, +5.6) | 1.723 vs 1.705 | -6.0 s |
| published | 0.5 | -2.4 (-5.4, +0.6) | -1.9 (-6.3, +1.8) | -2.9 (-5.6, +0.0) | +0.3 (-2.8, +3.5) | +3.2 (+0.7, +7.1) | -2.3 (-5.6, +2.4) | 0.449 vs 0.509 | 0.0 s |
| published | 1 | -1.2 (-2.9, +0.8) | -0.6 (-4.2, +3.9) | -1.7 (-3.8, +0.0) | +3.0 (+0.7, +6.6) | +5.1 (+1.5, +12.3) | +1.2 (-2.4, +6.5) | 0.888 vs 0.938 | -6.0 s |
| published | 1.5 | +0.9 (+0.0, +2.3) | +1.9 (+0.0, +4.8) | +0.0 (+0.0, +0.0) | +3.0 (+0.9, +6.5) | +3.8 (+0.8, +9.7) | +2.3 (-0.9, +6.7) | 1.358 vs 1.597 | 0.0 s |
| published | 1.75 | -2.1 (-4.4, +0.0) | -3.2 (-6.9, +2.6) | -1.2 (-2.5, +0.0) | +3.6 (+0.5, +7.8) | +5.7 (+2.6, +11.0) | +1.7 (-2.4, +7.4) | 1.857 vs 1.597 | -6.0 s |

## Retrospective matched-rate differences, T-BD-S3 - reference (points) (POST HOC, EXPLORATORY: retrospective matched-rate comparison (held-out FA/h; not a selection))

| protocol | fa_target | reference | d_sensitivity standard | d_sensitivity timely | d_short standard | d_short timely |
|---|---|---|---|---|---|---|
| majority | 0.5 | LGBM-TB | 3.4 | -1.9 | 9.2 | -0.2 |
| majority | 0.5 | T-B | -6.9 | 1.1 | -6.1 | 5.3 |
| majority | 0.5 | T-BD | 4.5 | 6.4 | 4.5 | 7.2 |
| majority | 1 | LGBM-TB | -1.8 | 5 | 1.3 | 12.6 |
| majority | 1 | T-B | -0.9 | 3.1 | 1 | 6.7 |
| majority | 1 | T-BD | 1.2 | 5.1 | 2.4 | 9 |
| majority | 1.5 | LGBM-TB | -6.9 | 7.3 | -6.9 | 11.7 |
| majority | 1.5 | T-B | -5.6 | 4.3 | -6.5 | 4.2 |
| majority | 1.5 | T-BD | -1.3 | 2.3 | -0.7 | 4.6 |
| majority | 1.75 | LGBM-TB | -4.9 | 4.6 | -5.5 | 8 |
| majority | 1.75 | T-B | -3.9 | 6.1 | -4.8 | 6.6 |
| majority | 1.75 | T-BD | -0.8 | 5 | -0.5 | 8 |
| published | 0.5 | LGBM-TB | -0.1 | -9.4 | 8.3 | -7.3 |
| published | 0.5 | T-B | -7.2 | -2.5 | -0.9 | 4.2 |
| published | 0.5 | T-BD | -0.1 | 1.2 | 0.8 | 4.2 |
| published | 1 | LGBM-TB | -6.6 | 4.3 | -7.6 | 6.1 |
| published | 1 | T-B | -5.2 | 4.2 | -6.7 | 6.8 |
| published | 1 | T-BD | -0.5 | 3 | -0.2 | 5 |
| published | 1.5 | LGBM-TB | -0.7 | -1.9 | -0.1 | -1.8 |
| published | 1.5 | T-B | -8 | 9.8 | -13.1 | 10.5 |
| published | 1.5 | T-BD | 4 | 3.8 | 4.5 | 4.1 |
| published | 1.75 | LGBM-TB | -5.1 | -1.3 | -5.7 | 0.1 |
| published | 1.75 | T-B | -11.1 | 8.9 | -16.5 | 10.6 |
| published | 1.75 | T-BD | -4.3 | 3.5 | -5.6 | 5.3 |
