# Lighter smoothing: T-BD and T-B

**EXPLORATORY, post hoc; internal support only, not independent confirmation.** Frozen criteria sha256 `bb32b5c7f5543735c07dc8989c1c14b30f7e0aa8fe1db052ba9bca6ddbc20876`.

## Criteria (primary rows decide; the rest are descriptive)

| arm | reference | fa_target | role | P1 | G1 | G2 | G3 | R1 | R2 | R3 | supported | P1_adjusted | G1_adjusted | supported_adjusted |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| T-BD-S1 | T-BD | 0.5 | secondary (descriptive) | False | False | True | True | True | True | True | False | False | False | False |
| T-BD-S3 | T-BD | 0.5 | secondary (descriptive) | False | False | True | True | True | True | True | False | False | False | False |
| T-B-S1 | T-B | 0.5 | secondary (descriptive) | True | False | False | True | True | True | False | False | False | False | False |
| T-B-S3 | T-B | 0.5 | secondary (descriptive) | True | False | True | True | True | True | False | False | False | False | False |
| T-BD-S1 | T-BD | 1 | primary | True | False | True | True | True | True | True | False | True | False | False |
| T-BD-S3 | T-BD | 1 | primary | True | True | True | True | True | True | True | True | True | True | True |
| T-B-S1 | T-B | 1 | secondary (descriptive) | True | False | True | True | True | True | False | False | True | False | False |
| T-B-S3 | T-B | 1 | secondary (descriptive) | True | False | True | True | True | True | False | False | True | False | False |

## Retrospective matched-rate differences at FA/h = target (points)

| arm | reference | fa_target | d_timely_short | d_timely_short_ci_low | d_timely_short_ci_high | d_sensitivity | d_sensitivity_ci_low | d_sensitivity_ci_high | d_timely_short_ci_low_adj | d_timely_short_ci_high_adj | d_sensitivity_ci_low_adj | d_sensitivity_ci_high_adj |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| T-BD-S1 | T-BD | 0.5 | 8.7 | -3.2 | 16.7 | -1.4 | -21.5 | 4.2 | -5.5 | 17.8 | -27.9 | 5.5 |
| T-BD-S3 | T-BD | 0.5 | 7.2 | -3.5 | 12.9 | 4.5 | -19 | 9.9 | -5.5 | 14.1 | -23.4 | 11.1 |
| T-B-S1 | T-B | 0.5 | 5.6 | 0.7 | 16.6 | -16.9 | -23.5 | 0.9 | -0.2 | 17.7 | -24.7 | 3.1 |
| T-B-S3 | T-B | 0.5 | 8.8 | 0.2 | 16.5 | -15.4 | -24.9 | -1.1 | -0.6 | 17.4 | -26.7 | -0.1 |
| T-BD-S1 | T-BD | 1 | 11.4 | 6.4 | 20.8 | -3.6 | -8 | 2.5 | 5.7 | 22.1 | -8.8 | 3.2 |
| T-BD-S3 | T-BD | 1 | 9 | 4.2 | 15.5 | 1.2 | -1.6 | 5.5 | 3.5 | 16.7 | -2.3 | 6.2 |
| T-B-S1 | T-B | 1 | 10.2 | 4.1 | 16 | -6.5 | -14.6 | -2.2 | 3.3 | 16.6 | -16.4 | -1.6 |
| T-B-S3 | T-B | 1 | 6 | 1.4 | 9.7 | 1.1 | -5.2 | 2.4 | 1 | 10.6 | -7.9 | 2.7 |

## Actual cross-fitted operating points

| model | fa_target | fa_per_h | meets_target | mean_smooth | sensitivity | sensitivity_short | timely | timely_short | latency_median_s | patients_fa_gt1 | patients_no_fa |
|---|---|---|---|---|---|---|---|---|---|---|---|
| T-BD | 0.5 | 0.51 | False | 5.8 | 45.73 | 26.26 | 33.13 | 7.91 | 49 | 12 | 60 |
| T-BD-S1 | 0.5 | 0.37 | True | 1 | 36.18 | 15.47 | 32.32 | 10.79 | 39.5 | 7 | 63 |
| T-BD-S3 | 0.5 | 0.38 | True | 3 | 41.06 | 20.5 | 33.33 | 8.99 | 44.5 | 9 | 64 |
| T-B | 0.5 | 0.44 | True | 7 | 53.46 | 32.37 | 36.99 | 8.63 | 49 | 8 | 59 |
| T-B-S1 | 0.5 | 0.62 | False | 1 | 42.68 | 24.82 | 37.6 | 17.63 | 33 | 11 | 59 |
| T-B-S3 | 0.5 | 0.54 | False | 3 | 43.29 | 25.9 | 39.02 | 20.5 | 37 | 11 | 59 |
| T-BD | 1 | 0.98 | True | 5.8 | 62.6 | 44.96 | 42.28 | 15.11 | 44 | 19 | 48 |
| T-BD-S1 | 1 | 0.98 | True | 1 | 58.94 | 39.93 | 48.37 | 26.62 | 33 | 22 | 46 |
| T-BD-S3 | 1 | 0.79 | True | 3 | 61.79 | 45.32 | 46.14 | 23.38 | 39 | 16 | 52 |
| T-B | 1 | 1.01 | False | 6.6 | 65.04 | 46.76 | 44.51 | 17.63 | 40 | 21 | 45 |
| T-B-S1 | 1 | 0.97 | True | 1 | 57.72 | 39.57 | 48.37 | 27.34 | 30 | 22 | 46 |
| T-B-S3 | 1 | 0.88 | True | 3 | 64.02 | 47.12 | 46.34 | 22.66 | 36 | 20 | 46 |
