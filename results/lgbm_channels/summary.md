# LGBM-TB (Direction 2)

**EXPLORATORY: patient-cross-fitted, not strictly nested; not independent confirmation.**

## Verdict

```
{
  "arm": "LGBM-TB",
  "reference": "T-B",
  "matched_fa_per_h": 1.0119427477436411,
  "d_sensitivity": 0.009636332172215045,
  "ci": [
    -0.08493449362902937,
    0.08383122538566638
  ],
  "d_short": -0.002361671530928644,
  "d_short_ci": [
    -0.13563950215268047,
    0.10737742734199468
  ],
  "d_long": 0.0252225238987287,
  "d_long_ci": [
    -0.03829207604616197,
    0.09336166174237723
  ],
  "realised_fa_per_h_arm": 1.0392925517367124,
  "folds_ahead": 3,
  "top_patient_share": 1.7142857142857142,
  "primary_criteria": {
    "d_sensitivity_at_least_min": false,
    "d_sensitivity_ci_low_above_0": false,
    "realised_fa_within_limit": true,
    "short_ci_low_at_least_min": false
  },
  "primary_met": false,
  "robustness_criteria": {
    "positive_without_16": true,
    "positive_without_41": true,
    "positive_without_16_and_41": true,
    "folds_ahead_at_least_min": true,
    "top_patient_share_below_max": false
  },
  "robustness_met": false,
  "deferred": {
    "other_arms": [
      "LGBM-C1",
      "LGBM-TBD"
    ],
    "all_positive_rows_control": true
  },
  "interpretation": "not supported by the frozen criteria",
  "label": "EXPLORATORY: patient-cross-fitted, not strictly nested; not independent confirmation",
  "frozen_sha256": "7cd7678cd32e734167bc88a3e230d1c9967e4583ac96a864eecd93332123f647"
}
```

## Operating points

| model | protocol | fa_target | n_events | sensitivity | sensitivity_short | sensitivity_long | fa_per_h | n_false_alarms | label |
|---|---|---|---|---|---|---|---|---|---|
| LGBM-TB | majority | 1.000 | 492 | 0.665 | 0.471 | 0.916 | 1.039 | 114 | RETROSPECTIVE, post hoc comparison on the patients that suggested it; patient-cross-fitted, not strictly nested; not independent confirmation |
| LightGBM | majority | 1.000 | 492 | 0.384 | 0.216 | 0.603 | 1.003 | 110 | RETROSPECTIVE, post hoc comparison on the patients that suggested it; patient-cross-fitted, not strictly nested; not independent confirmation |
| T-B | majority | 1.000 | 492 | 0.650 | 0.468 | 0.888 | 1.012 | 111 | RETROSPECTIVE, post hoc comparison on the patients that suggested it; patient-cross-fitted, not strictly nested; not independent confirmation |
| LGBM-TB | majority | 0.500 | 492 | 0.486 | 0.230 | 0.818 | 0.602 | 66 | RETROSPECTIVE, post hoc comparison on the patients that suggested it; patient-cross-fitted, not strictly nested; not independent confirmation |
| LightGBM | majority | 0.500 | 492 | 0.270 | 0.068 | 0.533 | 0.565 | 62 | RETROSPECTIVE, post hoc comparison on the patients that suggested it; patient-cross-fitted, not strictly nested; not independent confirmation |
| T-B | majority | 0.500 | 492 | 0.535 | 0.324 | 0.808 | 0.438 | 48 | RETROSPECTIVE, post hoc comparison on the patients that suggested it; patient-cross-fitted, not strictly nested; not independent confirmation |
| LGBM-TB | published | 1.000 | 330 | 0.821 | 0.637 | 0.988 | 1.018 | 102 | RETROSPECTIVE, post hoc comparison on the patients that suggested it; patient-cross-fitted, not strictly nested; not independent confirmation |
| LightGBM | published | 1.000 | 330 | 0.470 | 0.229 | 0.688 | 1.058 | 106 | RETROSPECTIVE, post hoc comparison on the patients that suggested it; patient-cross-fitted, not strictly nested; not independent confirmation |
| T-B | published | 1.000 | 330 | 0.794 | 0.605 | 0.965 | 0.948 | 95 | RETROSPECTIVE, post hoc comparison on the patients that suggested it; patient-cross-fitted, not strictly nested; not independent confirmation |
| LGBM-TB | published | 0.500 | 330 | 0.703 | 0.433 | 0.948 | 0.749 | 75 | RETROSPECTIVE, post hoc comparison on the patients that suggested it; patient-cross-fitted, not strictly nested; not independent confirmation |
| LightGBM | published | 0.500 | 330 | 0.400 | 0.140 | 0.636 | 0.599 | 60 | RETROSPECTIVE, post hoc comparison on the patients that suggested it; patient-cross-fitted, not strictly nested; not independent confirmation |
| T-B | published | 0.500 | 330 | 0.691 | 0.446 | 0.913 | 0.459 | 46 | RETROSPECTIVE, post hoc comparison on the patients that suggested it; patient-cross-fitted, not strictly nested; not independent confirmation |

## Matched FA/h

| arm | reference | protocol | fa_target | exclusion | fa_point | fa_value | sensitivity_arm | sensitivity_ref | d_sensitivity | d_sensitivity_ci_low | d_sensitivity_ci_high | d_short | d_short_ci_low | d_long | d_long_ci_low |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| LGBM-TB | T-B | majority | 1.000 | all patients | lowest_realised | 1.012 | 0.660 | 0.650 | 0.010 | -0.085 | 0.084 | -0.002 | -0.136 | 0.025 | -0.038 |
| LGBM-TB | T-B | majority | 1.000 | all patients | 1 | 1.000 | 0.658 | 0.649 | 0.009 | -0.073 | 0.086 | -0.003 | -0.122 | 0.026 | -0.029 |
| LGBM-TB | T-B | majority | 1.000 | all patients | 0.75 | 0.750 | 0.608 | 0.611 | -0.003 | -0.177 | 0.083 | -0.029 | -0.250 | 0.032 | -0.069 |
| LGBM-TB | T-B | majority | 1.000 | all patients | 0.5 | 0.500 | 0.465 | 0.509 | -0.043 | -0.198 | 0.084 | -0.106 | -0.273 | 0.039 | -0.097 |
| LGBM-TB | T-B | majority | 1.000 | without 16 | lowest_realised | 1.009 | 0.649 | 0.628 | 0.021 | -0.066 | 0.094 | 0.016 | -0.121 | 0.026 | -0.037 |
| LGBM-TB | T-B | majority | 1.000 | without 16 | 1 | 1.000 | 0.648 | 0.627 | 0.021 | -0.059 | 0.096 | 0.015 | -0.116 | 0.026 | -0.028 |
| LGBM-TB | T-B | majority | 1.000 | without 16 | 0.75 | 0.750 | 0.604 | 0.594 | 0.011 | -0.089 | 0.096 | -0.012 | -0.146 | 0.032 | -0.051 |
| LGBM-TB | T-B | majority | 1.000 | without 16 | 0.5 | 0.500 | 0.521 | 0.513 | 0.007 | -0.100 | 0.099 | -0.042 | -0.163 | 0.055 | -0.086 |
| LGBM-TB | T-B | majority | 1.000 | without 41 | lowest_realised | 1.037 | 0.645 | 0.643 | 0.003 | -0.090 | 0.080 | 0.001 | -0.137 | 0.005 | -0.043 |
| LGBM-TB | T-B | majority | 1.000 | without 41 | 1 | 1.000 | 0.640 | 0.639 | 0.001 | -0.074 | 0.080 | -0.002 | -0.115 | 0.006 | -0.039 |
| LGBM-TB | T-B | majority | 1.000 | without 41 | 0.75 | 0.750 | 0.596 | 0.609 | -0.013 | -0.174 | 0.066 | -0.032 | -0.247 | 0.016 | -0.050 |
| LGBM-TB | T-B | majority | 1.000 | without 41 | 0.5 | 0.500 | 0.456 | 0.515 | -0.059 | -0.184 | 0.056 | -0.112 | -0.259 | 0.023 | -0.054 |
| LGBM-TB | T-B | majority | 1.000 | without 16 and 41 | lowest_realised | 1.035 | 0.629 | 0.616 | 0.014 | -0.071 | 0.090 | 0.021 | -0.125 | 0.005 | -0.038 |
| LGBM-TB | T-B | majority | 1.000 | without 16 and 41 | 1 | 1.000 | 0.625 | 0.613 | 0.012 | -0.066 | 0.089 | 0.018 | -0.115 | 0.006 | -0.038 |
| LGBM-TB | T-B | majority | 1.000 | without 16 and 41 | 0.75 | 0.750 | 0.589 | 0.589 | 0.000 | -0.090 | 0.081 | -0.013 | -0.159 | 0.015 | -0.040 |
| LGBM-TB | T-B | majority | 1.000 | without 16 and 41 | 0.5 | 0.500 | 0.509 | 0.519 | -0.010 | -0.096 | 0.074 | -0.043 | -0.172 | 0.028 | -0.042 |
| LGBM-TB | LightGBM | majority | 1.000 | all patients | lowest_realised | 1.003 | 0.658 | 0.384 | 0.274 | 0.112 | 0.382 | 0.247 | 0.007 | 0.309 | 0.127 |
| LGBM-TB | LightGBM | majority | 1.000 | all patients | 1 | 1.000 | 0.658 | 0.384 | 0.274 | 0.121 | 0.392 | 0.247 | 0.040 | 0.309 | 0.131 |
| LGBM-TB | LightGBM | majority | 1.000 | all patients | 0.75 | 0.750 | 0.608 | 0.349 | 0.259 | 0.051 | 0.372 | 0.225 | -0.033 | 0.303 | 0.126 |
| LGBM-TB | LightGBM | majority | 1.000 | all patients | 0.5 | 0.500 | 0.465 | 0.289 | 0.176 | 0.012 | 0.325 | 0.118 | -0.069 | 0.252 | 0.097 |
| LGBM-TB | LightGBM | majority | 1.000 | without 16 | lowest_realised | 0.944 | 0.639 | 0.391 | 0.247 | 0.090 | 0.366 | 0.188 | -0.009 | 0.304 | 0.130 |
| LGBM-TB | LightGBM | majority | 1.000 | without 16 | 1 | 1.000 | 0.648 | 0.396 | 0.251 | 0.114 | 0.390 | 0.194 | 0.032 | 0.306 | 0.129 |
| LGBM-TB | LightGBM | majority | 1.000 | without 16 | 0.75 | 0.750 | 0.604 | 0.369 | 0.235 | 0.086 | 0.351 | 0.166 | -0.019 | 0.302 | 0.134 |
| LGBM-TB | LightGBM | majority | 1.000 | without 16 | 0.5 | 0.500 | 0.521 | 0.322 | 0.199 | 0.037 | 0.321 | 0.109 | -0.060 | 0.285 | 0.105 |
| LGBM-TB | LightGBM | majority | 1.000 | without 41 | lowest_realised | 1.028 | 0.644 | 0.407 | 0.237 | 0.081 | 0.348 | 0.254 | 0.010 | 0.211 | 0.114 |
| LGBM-TB | LightGBM | majority | 1.000 | without 41 | 1 | 1.000 | 0.640 | 0.403 | 0.236 | 0.102 | 0.343 | 0.252 | 0.054 | 0.212 | 0.114 |
| LGBM-TB | LightGBM | majority | 1.000 | without 41 | 0.75 | 0.750 | 0.596 | 0.369 | 0.227 | 0.042 | 0.333 | 0.229 | -0.022 | 0.223 | 0.113 |
| LGBM-TB | LightGBM | majority | 1.000 | without 41 | 0.5 | 0.500 | 0.456 | 0.305 | 0.151 | 0.009 | 0.288 | 0.115 | -0.069 | 0.207 | 0.105 |
| LGBM-TB | LightGBM | majority | 1.000 | without 16 and 41 | lowest_realised | 0.968 | 0.621 | 0.419 | 0.202 | 0.078 | 0.310 | 0.195 | -0.008 | 0.210 | 0.111 |
| LGBM-TB | LightGBM | majority | 1.000 | without 16 and 41 | 1 | 1.000 | 0.625 | 0.422 | 0.203 | 0.087 | 0.329 | 0.198 | 0.023 | 0.208 | 0.106 |
| LGBM-TB | LightGBM | majority | 1.000 | without 16 and 41 | 0.75 | 0.750 | 0.589 | 0.396 | 0.193 | 0.061 | 0.304 | 0.169 | -0.027 | 0.221 | 0.111 |
| LGBM-TB | LightGBM | majority | 1.000 | without 16 and 41 | 0.5 | 0.500 | 0.509 | 0.347 | 0.162 | 0.038 | 0.285 | 0.111 | -0.069 | 0.221 | 0.115 |
| LGBM-TB | T-B | majority | 0.500 | all patients | lowest_realised | 0.438 | 0.447 | 0.535 | -0.088 | -0.217 | 0.018 | -0.128 | -0.296 | -0.036 | -0.130 |
| LGBM-TB | T-B | majority | 0.500 | all patients | 1 | 1.000 | 0.601 | 0.685 | -0.084 | -0.261 | 0.037 | -0.145 | -0.356 | -0.005 | -0.086 |
| LGBM-TB | T-B | majority | 0.500 | all patients | 0.75 | 0.750 | 0.536 | 0.643 | -0.107 | -0.270 | 0.034 | -0.168 | -0.379 | -0.028 | -0.109 |
| LGBM-TB | T-B | majority | 0.500 | all patients | 0.5 | 0.500 | 0.463 | 0.567 | -0.104 | -0.239 | 0.097 | -0.153 | -0.331 | -0.039 | -0.108 |
| LGBM-TB | T-B | majority | 0.500 | without 16 | lowest_realised | 0.426 | 0.518 | 0.537 | -0.019 | -0.095 | 0.029 | -0.011 | -0.109 | -0.027 | -0.130 |
| LGBM-TB | T-B | majority | 0.500 | without 16 | 1 | 1.000 | 0.669 | 0.673 | -0.003 | -0.083 | 0.055 | -0.012 | -0.114 | 0.005 | -0.062 |
| LGBM-TB | T-B | majority | 0.500 | without 16 | 0.75 | 0.750 | 0.615 | 0.632 | -0.017 | -0.093 | 0.050 | -0.023 | -0.117 | -0.011 | -0.089 |
| LGBM-TB | T-B | majority | 0.500 | without 16 | 0.5 | 0.500 | 0.539 | 0.568 | -0.028 | -0.086 | 0.121 | -0.027 | -0.104 | -0.030 | -0.099 |
| LGBM-TB | T-B | majority | 0.500 | without 41 | lowest_realised | 0.449 | 0.448 | 0.535 | -0.087 | -0.220 | 0.022 | -0.132 | -0.293 | -0.018 | -0.078 |
| LGBM-TB | T-B | majority | 0.500 | without 41 | 1 | 1.000 | 0.580 | 0.668 | -0.088 | -0.259 | 0.041 | -0.149 | -0.356 | 0.008 | -0.056 |
| LGBM-TB | T-B | majority | 0.500 | without 41 | 0.75 | 0.750 | 0.520 | 0.629 | -0.109 | -0.273 | 0.035 | -0.172 | -0.370 | -0.011 | -0.067 |
| LGBM-TB | T-B | majority | 0.500 | without 41 | 0.5 | 0.500 | 0.458 | 0.558 | -0.100 | -0.244 | 0.098 | -0.151 | -0.326 | -0.020 | -0.069 |
| LGBM-TB | T-B | majority | 0.500 | without 16 and 41 | lowest_realised | 0.437 | 0.526 | 0.538 | -0.012 | -0.077 | 0.034 | -0.011 | -0.107 | -0.013 | -0.076 |
| LGBM-TB | T-B | majority | 0.500 | without 16 and 41 | 1 | 1.000 | 0.652 | 0.651 | 0.001 | -0.072 | 0.057 | -0.013 | -0.117 | 0.016 | -0.042 |
| LGBM-TB | T-B | majority | 0.500 | without 16 and 41 | 0.75 | 0.750 | 0.603 | 0.614 | -0.011 | -0.081 | 0.057 | -0.022 | -0.122 | 0.001 | -0.054 |
| LGBM-TB | T-B | majority | 0.500 | without 16 and 41 | 0.5 | 0.500 | 0.539 | 0.558 | -0.019 | -0.068 | 0.121 | -0.023 | -0.100 | -0.015 | -0.062 |
| LGBM-TB | LightGBM | majority | 0.500 | all patients | lowest_realised | 0.565 | 0.478 | 0.270 | 0.208 | 0.112 | 0.321 | 0.155 | 0.065 | 0.276 | 0.135 |
| LGBM-TB | LightGBM | majority | 0.500 | all patients | 1 | 1.000 | 0.601 | 0.361 | 0.240 | 0.098 | 0.390 | 0.178 | 0.025 | 0.319 | 0.141 |
| LGBM-TB | LightGBM | majority | 0.500 | all patients | 0.75 | 0.750 | 0.536 | 0.316 | 0.220 | 0.102 | 0.360 | 0.162 | 0.040 | 0.296 | 0.135 |
| LGBM-TB | LightGBM | majority | 0.500 | all patients | 0.5 | 0.500 | 0.463 | 0.250 | 0.213 | 0.117 | 0.331 | 0.156 | 0.061 | 0.287 | 0.149 |
| LGBM-TB | LightGBM | majority | 0.500 | without 16 | lowest_realised | 0.537 | 0.549 | 0.307 | 0.242 | 0.139 | 0.340 | 0.192 | 0.078 | 0.289 | 0.141 |
| LGBM-TB | LightGBM | majority | 0.500 | without 16 | 1 | 1.000 | 0.669 | 0.379 | 0.290 | 0.160 | 0.411 | 0.257 | 0.109 | 0.321 | 0.142 |
| LGBM-TB | LightGBM | majority | 0.500 | without 16 | 0.75 | 0.750 | 0.615 | 0.353 | 0.262 | 0.149 | 0.387 | 0.218 | 0.090 | 0.305 | 0.145 |
| LGBM-TB | LightGBM | majority | 0.500 | without 16 | 0.5 | 0.500 | 0.539 | 0.294 | 0.246 | 0.152 | 0.356 | 0.193 | 0.089 | 0.296 | 0.157 |
| LGBM-TB | LightGBM | majority | 0.500 | without 41 | lowest_realised | 0.579 | 0.473 | 0.294 | 0.178 | 0.096 | 0.284 | 0.159 | 0.062 | 0.208 | 0.114 |
| LGBM-TB | LightGBM | majority | 0.500 | without 41 | 1 | 1.000 | 0.580 | 0.384 | 0.196 | 0.076 | 0.320 | 0.178 | 0.024 | 0.224 | 0.118 |
| LGBM-TB | LightGBM | majority | 0.500 | without 41 | 0.75 | 0.750 | 0.520 | 0.337 | 0.183 | 0.080 | 0.301 | 0.163 | 0.032 | 0.214 | 0.119 |
| LGBM-TB | LightGBM | majority | 0.500 | without 41 | 0.5 | 0.500 | 0.458 | 0.268 | 0.190 | 0.099 | 0.303 | 0.160 | 0.059 | 0.237 | 0.130 |
| LGBM-TB | LightGBM | majority | 0.500 | without 16 and 41 | lowest_realised | 0.550 | 0.548 | 0.341 | 0.208 | 0.123 | 0.311 | 0.199 | 0.085 | 0.218 | 0.122 |
| LGBM-TB | LightGBM | majority | 0.500 | without 16 and 41 | 1 | 1.000 | 0.652 | 0.411 | 0.241 | 0.131 | 0.342 | 0.256 | 0.108 | 0.224 | 0.119 |
| LGBM-TB | LightGBM | majority | 0.500 | without 16 and 41 | 0.75 | 0.750 | 0.603 | 0.383 | 0.220 | 0.126 | 0.328 | 0.221 | 0.090 | 0.219 | 0.122 |
| LGBM-TB | LightGBM | majority | 0.500 | without 16 and 41 | 0.5 | 0.500 | 0.539 | 0.321 | 0.218 | 0.133 | 0.330 | 0.201 | 0.090 | 0.238 | 0.131 |
| LGBM-TB | T-B | published | 1.000 | all patients | lowest_realised | 0.948 | 0.807 | 0.794 | 0.013 | -0.082 | 0.098 | 0.008 | -0.160 | 0.017 | -0.036 |
| LGBM-TB | T-B | published | 1.000 | all patients | 1 | 1.000 | 0.818 | 0.804 | 0.014 | -0.075 | 0.075 | 0.009 | -0.154 | 0.018 | -0.022 |
| LGBM-TB | T-B | published | 1.000 | all patients | 0.75 | 0.750 | 0.762 | 0.751 | 0.011 | -0.067 | 0.113 | -0.001 | -0.147 | 0.023 | -0.028 |
| LGBM-TB | T-B | published | 1.000 | all patients | 0.5 | 0.500 | 0.713 | 0.675 | 0.038 | -0.043 | 0.248 | 0.047 | -0.111 | 0.030 | -0.017 |
| LGBM-TB | T-B | published | 1.000 | without 16 | lowest_realised | 0.953 | 0.807 | 0.796 | 0.011 | -0.083 | 0.094 | 0.004 | -0.180 | 0.017 | -0.039 |
| LGBM-TB | T-B | published | 1.000 | without 16 | 1 | 1.000 | 0.816 | 0.804 | 0.012 | -0.074 | 0.077 | 0.006 | -0.166 | 0.018 | -0.025 |
| LGBM-TB | T-B | published | 1.000 | without 16 | 0.75 | 0.750 | 0.762 | 0.752 | 0.010 | -0.074 | 0.103 | -0.005 | -0.166 | 0.023 | -0.028 |
| LGBM-TB | T-B | published | 1.000 | without 16 | 0.5 | 0.500 | 0.711 | 0.680 | 0.031 | -0.048 | 0.226 | 0.032 | -0.131 | 0.030 | -0.018 |
| LGBM-TB | T-B | published | 1.000 | without 41 | lowest_realised | 0.970 | 0.785 | 0.782 | 0.003 | -0.081 | 0.082 | -0.001 | -0.175 | 0.008 | -0.021 |
| LGBM-TB | T-B | published | 1.000 | without 41 | 1 | 1.000 | 0.790 | 0.787 | 0.003 | -0.078 | 0.076 | -0.001 | -0.166 | 0.007 | -0.022 |
| LGBM-TB | T-B | published | 1.000 | without 41 | 0.75 | 0.750 | 0.748 | 0.742 | 0.006 | -0.071 | 0.108 | -0.002 | -0.167 | 0.015 | -0.015 |
| LGBM-TB | T-B | published | 1.000 | without 41 | 0.5 | 0.500 | 0.714 | 0.683 | 0.031 | -0.046 | 0.194 | 0.047 | -0.119 | 0.013 | -0.018 |
| LGBM-TB | T-B | published | 1.000 | without 16 and 41 | lowest_realised | 0.975 | 0.784 | 0.783 | 0.000 | -0.087 | 0.082 | -0.007 | -0.206 | 0.008 | -0.020 |
| LGBM-TB | T-B | published | 1.000 | without 16 and 41 | 1 | 1.000 | 0.788 | 0.787 | 0.001 | -0.080 | 0.074 | -0.005 | -0.181 | 0.007 | -0.019 |
| LGBM-TB | T-B | published | 1.000 | without 16 and 41 | 0.75 | 0.750 | 0.747 | 0.743 | 0.004 | -0.077 | 0.098 | -0.006 | -0.185 | 0.015 | -0.015 |
| LGBM-TB | T-B | published | 1.000 | without 16 and 41 | 0.5 | 0.500 | 0.712 | 0.690 | 0.022 | -0.056 | 0.183 | 0.030 | -0.139 | 0.013 | -0.019 |
| LGBM-TB | LightGBM | published | 1.000 | all patients | lowest_realised | 1.018 | 0.821 | 0.463 | 0.358 | 0.132 | 0.527 | 0.418 | 0.127 | 0.303 | 0.069 |
| LGBM-TB | LightGBM | published | 1.000 | all patients | 1 | 1.000 | 0.818 | 0.460 | 0.357 | 0.130 | 0.517 | 0.417 | 0.150 | 0.303 | 0.066 |
| LGBM-TB | LightGBM | published | 1.000 | all patients | 0.75 | 0.750 | 0.762 | 0.413 | 0.349 | 0.138 | 0.516 | 0.405 | 0.149 | 0.299 | 0.076 |
| LGBM-TB | LightGBM | published | 1.000 | all patients | 0.5 | 0.500 | 0.713 | 0.368 | 0.345 | 0.182 | 0.488 | 0.409 | 0.189 | 0.288 | 0.093 |
| LGBM-TB | LightGBM | published | 1.000 | without 16 | lowest_realised | 1.024 | 0.821 | 0.470 | 0.351 | 0.129 | 0.518 | 0.409 | 0.120 | 0.301 | 0.068 |
| LGBM-TB | LightGBM | published | 1.000 | without 16 | 1 | 1.000 | 0.816 | 0.467 | 0.349 | 0.128 | 0.515 | 0.407 | 0.131 | 0.301 | 0.066 |
| LGBM-TB | LightGBM | published | 1.000 | without 16 | 0.75 | 0.750 | 0.762 | 0.423 | 0.339 | 0.142 | 0.498 | 0.389 | 0.135 | 0.297 | 0.076 |
| LGBM-TB | LightGBM | published | 1.000 | without 16 | 0.5 | 0.500 | 0.711 | 0.379 | 0.332 | 0.164 | 0.472 | 0.386 | 0.168 | 0.287 | 0.092 |
| LGBM-TB | LightGBM | published | 1.000 | without 41 | lowest_realised | 1.041 | 0.796 | 0.528 | 0.269 | 0.104 | 0.433 | 0.399 | 0.110 | 0.120 | 0.054 |
| LGBM-TB | LightGBM | published | 1.000 | without 41 | 1 | 1.000 | 0.790 | 0.520 | 0.269 | 0.106 | 0.428 | 0.398 | 0.112 | 0.122 | 0.052 |
| LGBM-TB | LightGBM | published | 1.000 | without 41 | 0.75 | 0.750 | 0.748 | 0.469 | 0.279 | 0.119 | 0.428 | 0.402 | 0.129 | 0.137 | 0.061 |
| LGBM-TB | LightGBM | published | 1.000 | without 41 | 0.5 | 0.500 | 0.714 | 0.423 | 0.291 | 0.159 | 0.424 | 0.408 | 0.182 | 0.156 | 0.075 |
| LGBM-TB | LightGBM | published | 1.000 | without 16 and 41 | lowest_realised | 1.047 | 0.795 | 0.538 | 0.256 | 0.086 | 0.426 | 0.388 | 0.073 | 0.118 | 0.054 |
| LGBM-TB | LightGBM | published | 1.000 | without 16 and 41 | 1 | 1.000 | 0.788 | 0.531 | 0.257 | 0.087 | 0.425 | 0.386 | 0.083 | 0.121 | 0.050 |
| LGBM-TB | LightGBM | published | 1.000 | without 16 and 41 | 0.75 | 0.750 | 0.747 | 0.484 | 0.263 | 0.098 | 0.414 | 0.384 | 0.087 | 0.136 | 0.057 |
| LGBM-TB | LightGBM | published | 1.000 | without 16 and 41 | 0.5 | 0.500 | 0.712 | 0.440 | 0.273 | 0.137 | 0.411 | 0.383 | 0.137 | 0.156 | 0.073 |
| LGBM-TB | T-B | published | 0.500 | all patients | lowest_realised | 0.459 | 0.624 | 0.691 | -0.067 | -0.160 | 0.028 | -0.080 | -0.186 | -0.055 | -0.167 |
| LGBM-TB | T-B | published | 0.500 | all patients | 1 | 1.000 | 0.756 | 0.817 | -0.061 | -0.168 | 0.023 | -0.117 | -0.278 | -0.009 | -0.095 |
| LGBM-TB | T-B | published | 0.500 | all patients | 0.75 | 0.750 | 0.703 | 0.784 | -0.081 | -0.180 | 0.021 | -0.143 | -0.267 | -0.024 | -0.139 |
| LGBM-TB | T-B | published | 0.500 | all patients | 0.5 | 0.500 | 0.638 | 0.709 | -0.071 | -0.155 | 0.034 | -0.092 | -0.208 | -0.052 | -0.151 |
| LGBM-TB | T-B | published | 0.500 | without 16 | lowest_realised | 0.462 | 0.637 | 0.701 | -0.064 | -0.156 | 0.032 | -0.076 | -0.189 | -0.055 | -0.162 |
| LGBM-TB | T-B | published | 0.500 | without 16 | 1 | 1.000 | 0.762 | 0.819 | -0.057 | -0.171 | 0.026 | -0.114 | -0.288 | -0.009 | -0.088 |
| LGBM-TB | T-B | published | 0.500 | without 16 | 0.75 | 0.750 | 0.710 | 0.787 | -0.077 | -0.178 | 0.025 | -0.139 | -0.278 | -0.025 | -0.139 |
| LGBM-TB | T-B | published | 0.500 | without 16 | 0.5 | 0.500 | 0.649 | 0.717 | -0.068 | -0.151 | 0.042 | -0.087 | -0.212 | -0.052 | -0.143 |
| LGBM-TB | T-B | published | 0.500 | without 41 | lowest_realised | 0.470 | 0.648 | 0.687 | -0.039 | -0.114 | 0.041 | -0.077 | -0.191 | 0.004 | -0.022 |
| LGBM-TB | T-B | published | 0.500 | without 41 | 1 | 1.000 | 0.735 | 0.797 | -0.062 | -0.162 | 0.028 | -0.119 | -0.279 | 0.003 | -0.021 |
| LGBM-TB | T-B | published | 0.500 | without 41 | 0.75 | 0.750 | 0.689 | 0.768 | -0.079 | -0.167 | 0.024 | -0.147 | -0.276 | -0.001 | -0.027 |
| LGBM-TB | T-B | published | 0.500 | without 41 | 0.5 | 0.500 | 0.654 | 0.699 | -0.045 | -0.132 | 0.048 | -0.087 | -0.215 | 0.003 | -0.021 |
| LGBM-TB | T-B | published | 0.500 | without 16 and 41 | lowest_realised | 0.472 | 0.664 | 0.700 | -0.035 | -0.110 | 0.045 | -0.073 | -0.187 | 0.004 | -0.021 |
| LGBM-TB | T-B | published | 0.500 | without 16 and 41 | 1 | 1.000 | 0.742 | 0.800 | -0.058 | -0.162 | 0.031 | -0.115 | -0.288 | 0.003 | -0.021 |
| LGBM-TB | T-B | published | 0.500 | without 16 and 41 | 0.75 | 0.750 | 0.698 | 0.771 | -0.074 | -0.161 | 0.031 | -0.142 | -0.277 | -0.001 | -0.028 |
| LGBM-TB | T-B | published | 0.500 | without 16 and 41 | 0.5 | 0.500 | 0.669 | 0.709 | -0.041 | -0.121 | 0.061 | -0.082 | -0.216 | 0.003 | -0.020 |
| LGBM-TB | LightGBM | published | 0.500 | all patients | lowest_realised | 0.599 | 0.667 | 0.400 | 0.267 | 0.115 | 0.420 | 0.262 | 0.114 | 0.271 | 0.089 |
| LGBM-TB | LightGBM | published | 0.500 | all patients | 1 | 1.000 | 0.756 | 0.442 | 0.314 | 0.124 | 0.469 | 0.334 | 0.131 | 0.297 | 0.069 |
| LGBM-TB | LightGBM | published | 0.500 | all patients | 0.75 | 0.750 | 0.703 | 0.418 | 0.285 | 0.132 | 0.448 | 0.272 | 0.137 | 0.297 | 0.081 |
| LGBM-TB | LightGBM | published | 0.500 | all patients | 0.5 | 0.500 | 0.638 | 0.382 | 0.256 | 0.123 | 0.416 | 0.253 | 0.116 | 0.259 | 0.095 |
| LGBM-TB | LightGBM | published | 0.500 | without 16 | lowest_realised | 0.602 | 0.677 | 0.409 | 0.268 | 0.116 | 0.419 | 0.264 | 0.121 | 0.271 | 0.085 |
| LGBM-TB | LightGBM | published | 0.500 | without 16 | 1 | 1.000 | 0.762 | 0.451 | 0.311 | 0.130 | 0.470 | 0.330 | 0.156 | 0.295 | 0.071 |
| LGBM-TB | LightGBM | published | 0.500 | without 16 | 0.75 | 0.750 | 0.710 | 0.427 | 0.283 | 0.134 | 0.448 | 0.268 | 0.143 | 0.296 | 0.085 |
| LGBM-TB | LightGBM | published | 0.500 | without 16 | 0.5 | 0.500 | 0.649 | 0.391 | 0.258 | 0.129 | 0.416 | 0.258 | 0.130 | 0.258 | 0.096 |
| LGBM-TB | LightGBM | published | 0.500 | without 41 | lowest_realised | 0.613 | 0.671 | 0.458 | 0.213 | 0.104 | 0.316 | 0.257 | 0.099 | 0.163 | 0.072 |
| LGBM-TB | LightGBM | published | 0.500 | without 41 | 1 | 1.000 | 0.735 | 0.503 | 0.233 | 0.100 | 0.353 | 0.315 | 0.115 | 0.139 | 0.056 |
| LGBM-TB | LightGBM | published | 0.500 | without 41 | 0.75 | 0.750 | 0.689 | 0.477 | 0.213 | 0.109 | 0.328 | 0.262 | 0.116 | 0.156 | 0.065 |
| LGBM-TB | LightGBM | published | 0.500 | without 41 | 0.5 | 0.500 | 0.654 | 0.439 | 0.214 | 0.115 | 0.328 | 0.250 | 0.114 | 0.174 | 0.079 |
| LGBM-TB | LightGBM | published | 0.500 | without 16 and 41 | lowest_realised | 0.616 | 0.684 | 0.471 | 0.212 | 0.110 | 0.317 | 0.258 | 0.116 | 0.163 | 0.076 |
| LGBM-TB | LightGBM | published | 0.500 | without 16 and 41 | 1 | 1.000 | 0.742 | 0.516 | 0.226 | 0.100 | 0.352 | 0.311 | 0.122 | 0.137 | 0.054 |
| LGBM-TB | LightGBM | published | 0.500 | without 16 and 41 | 0.75 | 0.750 | 0.698 | 0.489 | 0.208 | 0.107 | 0.336 | 0.258 | 0.129 | 0.155 | 0.063 |
| LGBM-TB | LightGBM | published | 0.500 | without 16 and 41 | 0.5 | 0.500 | 0.669 | 0.453 | 0.216 | 0.113 | 0.331 | 0.255 | 0.121 | 0.174 | 0.082 |

## Per fold

| arm | reference | protocol | fa_target | fold | n_events | n_detected_arm | n_detected_ref | fa_per_h_arm | fa_per_h_ref |
|---|---|---|---|---|---|---|---|---|---|
| LGBM-TB | T-B | majority | 1.000 | 0 | 52 | 33 | 30 | 0.899 | 0.556 |
| LGBM-TB | T-B | majority | 1.000 | 1 | 60 | 39 | 34 | 1.896 | 1.387 |
| LGBM-TB | T-B | majority | 1.000 | 2 | 66 | 48 | 48 | 0.776 | 1.309 |
| LGBM-TB | T-B | majority | 1.000 | 3 | 151 | 96 | 92 | 0.361 | 0.321 |
| LGBM-TB | T-B | majority | 1.000 | 4 | 163 | 111 | 116 | 1.413 | 1.727 |
| LGBM-TB | LightGBM | majority | 1.000 | 0 | 52 | 33 | 20 | 0.899 | 0.984 |
| LGBM-TB | LightGBM | majority | 1.000 | 1 | 60 | 39 | 32 | 1.896 | 2.590 |
| LGBM-TB | LightGBM | majority | 1.000 | 2 | 66 | 48 | 27 | 0.776 | 0.339 |
| LGBM-TB | LightGBM | majority | 1.000 | 3 | 151 | 96 | 36 | 0.361 | 0.240 |
| LGBM-TB | LightGBM | majority | 1.000 | 4 | 163 | 111 | 74 | 1.413 | 0.942 |
| LGBM-TB | T-B | majority | 0.500 | 0 | 52 | 30 | 23 | 0.556 | 0.471 |
| LGBM-TB | T-B | majority | 0.500 | 1 | 60 | 30 | 33 | 1.202 | 1.156 |
| LGBM-TB | T-B | majority | 0.500 | 2 | 66 | 33 | 41 | 0.145 | 0.291 |
| LGBM-TB | T-B | majority | 0.500 | 3 | 151 | 76 | 76 | 0.120 | 0.040 |
| LGBM-TB | T-B | majority | 0.500 | 4 | 163 | 70 | 90 | 1.099 | 0.262 |
| LGBM-TB | LightGBM | majority | 0.500 | 0 | 52 | 30 | 17 | 0.556 | 0.642 |
| LGBM-TB | LightGBM | majority | 0.500 | 1 | 60 | 30 | 25 | 1.202 | 1.341 |
| LGBM-TB | LightGBM | majority | 0.500 | 2 | 66 | 33 | 23 | 0.145 | 0.194 |
| LGBM-TB | LightGBM | majority | 0.500 | 3 | 151 | 76 | 22 | 0.120 | 0.000 |
| LGBM-TB | LightGBM | majority | 0.500 | 4 | 163 | 70 | 46 | 1.099 | 0.733 |
| LGBM-TB | T-B | published | 1.000 | 0 | 36 | 30 | 29 | 0.916 | 0.458 |
| LGBM-TB | T-B | published | 1.000 | 1 | 27 | 23 | 23 | 2.308 | 1.455 |
| LGBM-TB | T-B | published | 1.000 | 2 | 29 | 25 | 22 | 0.790 | 0.790 |
| LGBM-TB | T-B | published | 1.000 | 3 | 143 | 120 | 114 | 0.300 | 0.514 |
| LGBM-TB | T-B | published | 1.000 | 4 | 95 | 73 | 74 | 0.871 | 1.804 |
| LGBM-TB | LightGBM | published | 1.000 | 0 | 36 | 30 | 20 | 0.916 | 1.282 |
| LGBM-TB | LightGBM | published | 1.000 | 1 | 27 | 23 | 22 | 2.308 | 2.559 |
| LGBM-TB | LightGBM | published | 1.000 | 2 | 29 | 25 | 20 | 0.790 | 0.526 |
| LGBM-TB | LightGBM | published | 1.000 | 3 | 143 | 120 | 39 | 0.300 | 0.214 |
| LGBM-TB | LightGBM | published | 1.000 | 4 | 95 | 73 | 54 | 0.871 | 0.747 |
| LGBM-TB | T-B | published | 0.500 | 0 | 36 | 29 | 24 | 0.504 | 0.183 |
| LGBM-TB | T-B | published | 0.500 | 1 | 27 | 23 | 23 | 2.158 | 1.305 |
| LGBM-TB | T-B | published | 0.500 | 2 | 29 | 22 | 22 | 0.158 | 0.158 |
| LGBM-TB | T-B | published | 0.500 | 3 | 143 | 93 | 92 | 0.514 | 0.086 |
| LGBM-TB | T-B | published | 0.500 | 4 | 95 | 65 | 67 | 0.373 | 0.684 |
| LGBM-TB | LightGBM | published | 0.500 | 0 | 36 | 29 | 15 | 0.504 | 0.824 |
| LGBM-TB | LightGBM | published | 0.500 | 1 | 27 | 23 | 21 | 2.158 | 1.656 |
| LGBM-TB | LightGBM | published | 0.500 | 2 | 29 | 22 | 18 | 0.158 | 0.105 |
| LGBM-TB | LightGBM | published | 0.500 | 3 | 143 | 93 | 31 | 0.514 | 0.129 |
| LGBM-TB | LightGBM | published | 0.500 | 4 | 95 | 65 | 47 | 0.373 | 0.249 |

## Influence

| arm | reference | protocol | fa_target | net_detected | n_patients_gain | n_patients_loss | sign_test_p | top_patient | top_patient_share | top3_share | min_d_sensitivity_leave_one_out | label |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| LGBM-TB | T-B | majority | 1.000 | 7 | 10 | 9 | 1.000 | 14.000 | 1.714 | 2.857 | -0.011 | RETROSPECTIVE, post hoc comparison on the patients that suggested it; patient-cross-fitted, not strictly nested; not independent confirmation |
| LGBM-TB | LightGBM | majority | 1.000 | 138 | 23 | 4 | 0.000 | 41.000 | 0.217 | 0.594 | 0.243 | RETROSPECTIVE, post hoc comparison on the patients that suggested it; patient-cross-fitted, not strictly nested; not independent confirmation |
| LGBM-TB | T-B | majority | 0.500 | -24 | 11 | 9 | 0.824 |  |  |  | -0.061 | RETROSPECTIVE, post hoc comparison on the patients that suggested it; patient-cross-fitted, not strictly nested; not independent confirmation |
| LGBM-TB | LightGBM | majority | 0.500 | 106 | 24 | 2 | 0.000 | 41.000 | 0.226 | 0.462 | 0.184 | RETROSPECTIVE, post hoc comparison on the patients that suggested it; patient-cross-fitted, not strictly nested; not independent confirmation |
| LGBM-TB | T-B | published | 1.000 | 9 | 8 | 7 | 1.000 | 14.000 | 0.667 | 1.444 | 0.010 | RETROSPECTIVE, post hoc comparison on the patients that suggested it; patient-cross-fitted, not strictly nested; not independent confirmation |
| LGBM-TB | LightGBM | published | 1.000 | 116 | 17 | 3 | 0.003 | 41.000 | 0.379 | 0.724 | 0.262 | RETROSPECTIVE, post hoc comparison on the patients that suggested it; patient-cross-fitted, not strictly nested; not independent confirmation |
| LGBM-TB | T-B | published | 0.500 | 4 | 9 | 5 | 0.424 | 20.000 | 0.750 | 2.000 | 0.003 | RETROSPECTIVE, post hoc comparison on the patients that suggested it; patient-cross-fitted, not strictly nested; not independent confirmation |
| LGBM-TB | LightGBM | published | 0.500 | 100 | 19 | 0 | 0.000 | 41.000 | 0.360 | 0.560 | 0.233 | RETROSPECTIVE, post hoc comparison on the patients that suggested it; patient-cross-fitted, not strictly nested; not independent confirmation |
