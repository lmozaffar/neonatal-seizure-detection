# Consensus-reference evaluation of saved predictions

**Post hoc, secondary, no success criterion.** Majority-vote results in `results/phase2/` stay primary and were not recomputed. Models were trained on majority-derived labels. Detection is causal with no collar, so these numbers are not directly comparable with published cSDR values. Selection folds' scores come from models fitted on the held-out patients. Compare C1 with A0 under the same reference and threshold source only.

R330 and R343 have different events and must not be pooled or compared as if one were an improvement on the other.

# R330_published_ge10s

Events: runs of seconds marked by all 3 experts, lasting at least 10 s; shorter runs are ambiguous.

## UNCHANGED: majority-selected configuration and threshold, saved in Phase 1/2

| model | FA/h target | detected / events | sensitivity [95% CI] | short detected / events | short sensitivity [95% CI] | false alarms / h | FA/h [95% CI] | above target |
|---|---|---|---|---|---|---|---|---|
| A0 | 1 | 143 / 330 | 43.3% [30.0, 60.8] | 34 / 157 | 21.7% [12.4, 31.9] | 75 / 100.17 | 0.749 [0.414, 1.181] | no |
| C1 | 1 | 225 / 330 | 68.2% [57.4, 78.7] | 69 / 157 | 43.9% [28.2, 57.4] | 87 / 100.17 | 0.868 [0.538, 1.299] | no |
| A0 | 0.5 | 122 / 330 | 37.0% [24.1, 54.3] | 20 / 157 | 12.7% [5.6, 18.4] | 45 / 100.17 | 0.449 [0.217, 0.752] | no |
| C1 | 0.5 | 193 / 330 | 58.5% [47.6, 71.7] | 55 / 157 | 35.0% [20.0, 49.1] | 46 / 100.17 | 0.459 [0.218, 0.767] | no |

C1 minus A0, paired patient bootstrap:

| FA/h target | Δ sensitivity [95% CI], points | Δ short CI, points | Δ FA/h CI |
|---|---|---|---|
| 1 | +24.8 [10.9, 36.0] | [4.2, 36.3] | [-0.302, 0.504] |
| 0.5 | +21.5 [11.8, 29.2] | [8.4, 36.9] | [-0.203, 0.207] |

Per fold:

| model | FA/h target | fold | detected / events | short | FA/h |
|---|---|---|---|---|---|
| A0 | 1 | 0 | 15 / 36 | 2 / 13 | 1.01 |
| A0 | 1 | 1 | 18 / 27 | 0 / 8 | 1.56 |
| A0 | 1 | 2 | 17 / 29 | 0 / 8 | 0.32 |
| A0 | 1 | 3 | 38 / 143 | 13 / 75 | 0.21 |
| A0 | 1 | 4 | 55 / 95 | 19 / 53 | 0.68 |
| C1 | 1 | 0 | 25 / 36 | 5 / 13 | 0.87 |
| C1 | 1 | 1 | 23 / 27 | 4 / 8 | 1.56 |
| C1 | 1 | 2 | 22 / 29 | 2 / 8 | 0.63 |
| C1 | 1 | 3 | 97 / 143 | 41 / 75 | 0.39 |
| C1 | 1 | 4 | 58 / 95 | 17 / 53 | 1.00 |
| A0 | 0.5 | 0 | 12 / 36 | 0 / 13 | 0.46 |
| A0 | 0.5 | 1 | 18 / 27 | 0 / 8 | 1.15 |
| A0 | 0.5 | 2 | 16 / 29 | 0 / 8 | 0.26 |
| A0 | 0.5 | 3 | 31 / 143 | 9 / 75 | 0.09 |
| A0 | 0.5 | 4 | 45 / 95 | 11 / 53 | 0.31 |
| C1 | 0.5 | 0 | 19 / 36 | 2 / 13 | 0.50 |
| C1 | 0.5 | 1 | 23 / 27 | 4 / 8 | 1.25 |
| C1 | 0.5 | 2 | 18 / 29 | 1 / 8 | 0.21 |
| C1 | 0.5 | 3 | 80 / 143 | 35 / 75 | 0.13 |
| C1 | 0.5 | 4 | 53 / 95 | 13 / 53 | 0.19 |

## RETUNED: saved published-protocol selection, other folds, candidate thresholds from pooled folds

| model | FA/h target | detected / events | sensitivity [95% CI] | short detected / events | short sensitivity [95% CI] | false alarms / h | FA/h [95% CI] | above target |
|---|---|---|---|---|---|---|---|---|
| A0 | 1 | 156 / 330 | 47.3% [33.0, 64.7] | 45 / 157 | 28.7% [16.0, 40.6] | 105 / 100.17 | 1.048 [0.588, 1.610] | yes |
| C1 | 1 | 249 / 330 | 75.5% [62.0, 85.3] | 83 / 157 | 52.9% [30.6, 71.1] | 93 / 100.17 | 0.928 [0.568, 1.392] | no |
| A0 | 0.5 | 125 / 330 | 37.9% [25.8, 55.0] | 22 / 157 | 14.0% [7.8, 19.5] | 52 / 100.17 | 0.519 [0.260, 0.842] | yes |
| C1 | 0.5 | 195 / 330 | 59.1% [48.9, 72.1] | 57 / 157 | 36.3% [23.4, 48.1] | 61 / 100.17 | 0.609 [0.285, 1.062] | yes |

C1 minus A0, paired patient bootstrap:

| FA/h target | Δ sensitivity [95% CI], points | Δ short CI, points | Δ FA/h CI |
|---|---|---|---|
| 1 | +28.2 [10.1, 43.2] | [1.8, 42.3] | [-0.592, 0.312] |
| 0.5 | +21.2 [13.2, 27.7] | [11.6, 33.1] | [-0.270, 0.468] |

Per fold:

| model | FA/h target | fold | detected / events | short | FA/h |
|---|---|---|---|---|---|
| A0 | 1 | 0 | 15 / 36 | 2 / 13 | 1.19 |
| A0 | 1 | 1 | 18 / 27 | 0 / 8 | 2.06 |
| A0 | 1 | 2 | 18 / 29 | 1 / 8 | 0.47 |
| A0 | 1 | 3 | 43 / 143 | 17 / 75 | 0.47 |
| A0 | 1 | 4 | 62 / 95 | 25 / 53 | 1.12 |
| C1 | 1 | 0 | 27 / 36 | 6 / 13 | 0.96 |
| C1 | 1 | 1 | 23 / 27 | 4 / 8 | 1.56 |
| C1 | 1 | 2 | 22 / 29 | 2 / 8 | 0.63 |
| C1 | 1 | 3 | 116 / 143 | 52 / 75 | 0.30 |
| C1 | 1 | 4 | 61 / 95 | 19 / 53 | 1.37 |
| A0 | 0.5 | 0 | 13 / 36 | 1 / 13 | 0.55 |
| A0 | 0.5 | 1 | 18 / 27 | 0 / 8 | 1.40 |
| A0 | 0.5 | 2 | 16 / 29 | 0 / 8 | 0.26 |
| A0 | 0.5 | 3 | 33 / 143 | 10 / 75 | 0.09 |
| A0 | 0.5 | 4 | 45 / 95 | 11 / 53 | 0.31 |
| C1 | 0.5 | 0 | 19 / 36 | 2 / 13 | 0.50 |
| C1 | 0.5 | 1 | 23 / 27 | 4 / 8 | 1.76 |
| C1 | 0.5 | 2 | 18 / 29 | 1 / 8 | 0.26 |
| C1 | 0.5 | 3 | 78 / 143 | 34 / 75 | 0.17 |
| C1 | 0.5 | 4 | 57 / 95 | 16 / 53 | 0.37 |

# R343_all3_no_min

Events: runs of seconds marked by all 3 experts, any length.

## UNCHANGED: majority-selected configuration and threshold, saved in Phase 1/2

| model | FA/h target | detected / events | sensitivity [95% CI] | short detected / events | short sensitivity [95% CI] | false alarms / h | FA/h [95% CI] | above target |
|---|---|---|---|---|---|---|---|---|
| A0 | 1 | 144 / 343 | 42.0% [29.0, 59.3] | 35 / 170 | 20.6% [12.0, 29.4] | 75 / 100.20 | 0.749 [0.414, 1.181] | no |
| C1 | 1 | 226 / 343 | 65.9% [53.7, 77.3] | 70 / 170 | 41.2% [24.5, 55.8] | 87 / 100.20 | 0.868 [0.538, 1.299] | no |
| A0 | 0.5 | 122 / 343 | 35.6% [23.3, 52.7] | 20 / 170 | 11.8% [5.2, 16.9] | 45 / 100.20 | 0.449 [0.216, 0.752] | no |
| C1 | 0.5 | 194 / 343 | 56.6% [45.2, 70.2] | 56 / 170 | 32.9% [17.6, 47.5] | 46 / 100.20 | 0.459 [0.218, 0.767] | no |

C1 minus A0, paired patient bootstrap:

| FA/h target | Δ sensitivity [95% CI], points | Δ short CI, points | Δ FA/h CI |
|---|---|---|---|
| 1 | +23.9 [9.8, 35.2] | [3.3, 34.8] | [-0.302, 0.504] |
| 0.5 | +21.0 [11.2, 28.7] | [7.5, 36.0] | [-0.203, 0.207] |

Per fold:

| model | FA/h target | fold | detected / events | short | FA/h |
|---|---|---|---|---|---|
| A0 | 1 | 0 | 15 / 38 | 2 / 15 | 1.01 |
| A0 | 1 | 1 | 18 / 27 | 0 / 8 | 1.56 |
| A0 | 1 | 2 | 17 / 29 | 0 / 8 | 0.32 |
| A0 | 1 | 3 | 38 / 145 | 13 / 77 | 0.21 |
| A0 | 1 | 4 | 56 / 104 | 20 / 62 | 0.68 |
| C1 | 1 | 0 | 25 / 38 | 5 / 15 | 0.87 |
| C1 | 1 | 1 | 23 / 27 | 4 / 8 | 1.56 |
| C1 | 1 | 2 | 22 / 29 | 2 / 8 | 0.63 |
| C1 | 1 | 3 | 98 / 145 | 42 / 77 | 0.39 |
| C1 | 1 | 4 | 58 / 104 | 17 / 62 | 0.99 |
| A0 | 0.5 | 0 | 12 / 38 | 0 / 15 | 0.46 |
| A0 | 0.5 | 1 | 18 / 27 | 0 / 8 | 1.15 |
| A0 | 0.5 | 2 | 16 / 29 | 0 / 8 | 0.26 |
| A0 | 0.5 | 3 | 31 / 145 | 9 / 77 | 0.09 |
| A0 | 0.5 | 4 | 45 / 104 | 11 / 62 | 0.31 |
| C1 | 0.5 | 0 | 19 / 38 | 2 / 15 | 0.50 |
| C1 | 0.5 | 1 | 23 / 27 | 4 / 8 | 1.25 |
| C1 | 0.5 | 2 | 18 / 29 | 1 / 8 | 0.21 |
| C1 | 0.5 | 3 | 81 / 145 | 36 / 77 | 0.13 |
| C1 | 0.5 | 4 | 53 / 104 | 13 / 62 | 0.19 |

## RETUNED: consensus FA/h on the other folds, candidate thresholds from the other folds only

| model | FA/h target | detected / events | sensitivity [95% CI] | short detected / events | short sensitivity [95% CI] | false alarms / h | FA/h [95% CI] | above target |
|---|---|---|---|---|---|---|---|---|
| A0 | 1 | 161 / 343 | 46.9% [33.1, 64.3] | 47 / 170 | 27.6% [16.5, 39.1] | 104 / 100.20 | 1.038 [0.573, 1.599] | yes |
| C1 | 1 | 249 / 343 | 72.6% [57.3, 83.8] | 84 / 170 | 49.4% [27.2, 68.8] | 100 / 100.20 | 0.998 [0.619, 1.460] | no |
| A0 | 0.5 | 121 / 343 | 35.3% [23.1, 52.7] | 21 / 170 | 12.4% [6.6, 18.0] | 49 / 100.20 | 0.489 [0.250, 0.776] | no |
| C1 | 0.5 | 209 / 343 | 60.9% [48.9, 72.8] | 63 / 170 | 37.1% [20.2, 52.1] | 46 / 100.20 | 0.459 [0.229, 0.741] | no |

C1 minus A0, paired patient bootstrap:

| FA/h target | Δ sensitivity [95% CI], points | Δ short CI, points | Δ FA/h CI |
|---|---|---|---|
| 1 | +25.7 [7.4, 41.1] | [-0.6, 39.6] | [-0.482, 0.379] |
| 0.5 | +25.7 [13.6, 34.5] | [9.5, 38.1] | [-0.338, 0.232] |

Per fold:

| model | FA/h target | fold | detected / events | short | FA/h |
|---|---|---|---|---|---|
| A0 | 1 | 0 | 17 / 38 | 2 / 15 | 1.37 |
| A0 | 1 | 1 | 19 / 27 | 1 / 8 | 2.01 |
| A0 | 1 | 2 | 20 / 29 | 2 / 8 | 0.47 |
| A0 | 1 | 3 | 43 / 145 | 17 / 77 | 0.43 |
| A0 | 1 | 4 | 62 / 104 | 25 / 62 | 0.93 |
| C1 | 1 | 0 | 25 / 38 | 5 / 15 | 0.92 |
| C1 | 1 | 1 | 23 / 27 | 4 / 8 | 1.71 |
| C1 | 1 | 2 | 22 / 29 | 2 / 8 | 0.74 |
| C1 | 1 | 3 | 118 / 145 | 54 / 77 | 0.43 |
| C1 | 1 | 4 | 61 / 104 | 19 / 62 | 1.37 |
| A0 | 0.5 | 0 | 13 / 38 | 1 / 15 | 0.37 |
| A0 | 0.5 | 1 | 18 / 27 | 0 / 8 | 1.30 |
| A0 | 0.5 | 2 | 16 / 29 | 0 / 8 | 0.26 |
| A0 | 0.5 | 3 | 30 / 145 | 9 / 77 | 0.13 |
| A0 | 0.5 | 4 | 44 / 104 | 11 / 62 | 0.44 |
| C1 | 0.5 | 0 | 19 / 38 | 2 / 15 | 0.50 |
| C1 | 0.5 | 1 | 23 / 27 | 4 / 8 | 1.20 |
| C1 | 0.5 | 2 | 18 / 29 | 1 / 8 | 0.21 |
| C1 | 0.5 | 3 | 91 / 145 | 39 / 77 | 0.04 |
| C1 | 0.5 | 4 | 58 / 104 | 17 / 62 | 0.37 |
