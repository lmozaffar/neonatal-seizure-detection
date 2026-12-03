# T-B vs T-BD (Direction 1, Part A)

**RETROSPECTIVE, post hoc comparison on the patients that suggested it; patient-cross-fitted, not strictly nested; not independent confirmation.**

Frozen criteria sha256 `027772e1280804780acff81da35e8565c0574be686113fc0959a062e7129b9ef`.

## Verdict

```
{
  "arm": "T-B",
  "reference": "T-BD",
  "matched_fa_per_h": 0.9845929437505697,
  "d_sensitivity": 0.020787978716365063,
  "ci": [
    -0.025012245117610764,
    0.08190791267178077
  ],
  "d_short": 0.014342621846765935,
  "d_short_ci": [
    -0.023691663326665724,
    0.05997256943439537
  ],
  "d_long": 0.02916091894883499,
  "d_long_ci": [
    -0.04588469222341398,
    0.11574449314102651
  ],
  "realised_fa_per_h_arm": 1.0119427477436411,
  "folds_ahead": 2,
  "top_patient_share": 0.8333333333333334,
  "primary_criteria": {
    "d_sensitivity_at_least_min": true,
    "d_sensitivity_ci_low_above_0": false,
    "short_ci_low_at_least_min": false,
    "realised_fa_within_limit": true
  },
  "primary_met": false,
  "robustness_criteria": {
    "positive_without_16": true,
    "positive_without_41": true,
    "positive_without_16_and_41": false,
    "folds_ahead_at_least_min": false,
    "top_patient_share_below_max": false
  },
  "robustness_met": false,
  "deferred": {
    "seed_sign_agreement": "4 of 5 seeds",
    "nested_keeps_sign": true
  },
  "interpretation": "not supported by the frozen criteria",
  "label": "RETROSPECTIVE, post hoc comparison on the patients that suggested it; patient-cross-fitted, not strictly nested; not independent confirmation",
  "frozen_sha256": "027772e1280804780acff81da35e8565c0574be686113fc0959a062e7129b9ef"
}
```

## Matched FA/h

| protocol | fa_target | exclusion | fa_point | fa_value | sensitivity_arm | sensitivity_ref | d_sensitivity | d_sensitivity_ci_low | d_sensitivity_ci_high | d_short | d_short_ci_low | d_short_ci_high | d_long | d_long_ci_low | d_long_ci_high |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| majority | 1.000 | all patients | lowest_realised | 0.985 | 0.647 | 0.626 | 0.021 | -0.025 | 0.082 | 0.014 | -0.024 | 0.060 | 0.029 | -0.046 | 0.116 |
| majority | 1.000 | all patients | 1 | 1.000 | 0.649 | 0.628 | 0.020 | -0.018 | 0.086 | 0.014 | -0.017 | 0.084 | 0.029 | -0.039 | 0.120 |
| majority | 1.000 | all patients | 0.75 | 0.750 | 0.611 | 0.564 | 0.047 | -0.024 | 0.105 | 0.033 | -0.031 | 0.084 | 0.065 | -0.039 | 0.157 |
| majority | 1.000 | all patients | 0.5 | 0.500 | 0.509 | 0.465 | 0.043 | -0.083 | 0.111 | 0.039 | -0.086 | 0.100 | 0.049 | -0.106 | 0.155 |
| majority | 1.000 | without 16 | lowest_realised | 0.981 | 0.624 | 0.604 | 0.021 | -0.028 | 0.087 | 0.012 | -0.029 | 0.066 | 0.029 | -0.044 | 0.117 |
| majority | 1.000 | without 16 | 1 | 1.000 | 0.627 | 0.607 | 0.020 | -0.021 | 0.091 | 0.011 | -0.023 | 0.097 | 0.028 | -0.038 | 0.126 |
| majority | 1.000 | without 16 | 0.75 | 0.750 | 0.594 | 0.550 | 0.044 | -0.031 | 0.104 | 0.021 | -0.039 | 0.074 | 0.065 | -0.037 | 0.154 |
| majority | 1.000 | without 16 | 0.5 | 0.500 | 0.513 | 0.480 | 0.033 | -0.083 | 0.109 | 0.005 | -0.081 | 0.065 | 0.060 | -0.095 | 0.162 |
| majority | 1.000 | without 41 | lowest_realised | 1.009 | 0.640 | 0.638 | 0.002 | -0.030 | 0.042 | 0.011 | -0.027 | 0.057 | -0.013 | -0.058 | 0.028 |
| majority | 1.000 | without 41 | 1 | 1.000 | 0.639 | 0.637 | 0.002 | -0.025 | 0.054 | 0.012 | -0.020 | 0.078 | -0.013 | -0.050 | 0.035 |
| majority | 1.000 | without 41 | 0.75 | 0.750 | 0.609 | 0.585 | 0.024 | -0.037 | 0.065 | 0.035 | -0.038 | 0.083 | 0.007 | -0.053 | 0.048 |
| majority | 1.000 | without 41 | 0.5 | 0.500 | 0.515 | 0.495 | 0.020 | -0.087 | 0.072 | 0.037 | -0.083 | 0.098 | -0.006 | -0.117 | 0.044 |
| majority | 1.000 | without 16 and 41 | lowest_realised | 1.006 | 0.613 | 0.616 | -0.002 | -0.034 | 0.042 | 0.007 | -0.034 | 0.058 | -0.013 | -0.056 | 0.030 |
| majority | 1.000 | without 16 and 41 | 1 | 1.000 | 0.613 | 0.615 | -0.002 | -0.029 | 0.051 | 0.008 | -0.029 | 0.082 | -0.013 | -0.048 | 0.036 |
| majority | 1.000 | without 16 and 41 | 0.75 | 0.750 | 0.589 | 0.575 | 0.015 | -0.043 | 0.056 | 0.021 | -0.047 | 0.070 | 0.007 | -0.055 | 0.050 |
| majority | 1.000 | without 16 and 41 | 0.5 | 0.500 | 0.519 | 0.518 | 0.001 | -0.089 | 0.048 | 0.002 | -0.089 | 0.061 | 0.001 | -0.110 | 0.044 |
| majority | 0.500 | all patients | lowest_realised | 0.438 | 0.535 | 0.422 | 0.113 | 0.011 | 0.250 | 0.104 | -0.006 | 0.259 | 0.124 | -0.004 | 0.283 |
| majority | 0.500 | all patients | 1 | 1.000 | 0.685 | 0.620 | 0.065 | 0.006 | 0.137 | 0.056 | 0.005 | 0.127 | 0.076 | -0.013 | 0.189 |
| majority | 0.500 | all patients | 0.75 | 0.750 | 0.643 | 0.570 | 0.072 | 0.002 | 0.171 | 0.055 | 0.002 | 0.154 | 0.096 | -0.014 | 0.236 |
| majority | 0.500 | all patients | 0.5 | 0.500 | 0.567 | 0.453 | 0.114 | -0.072 | 0.211 | 0.106 | -0.072 | 0.205 | 0.124 | -0.076 | 0.258 |
| majority | 0.500 | without 16 | lowest_realised | 0.426 | 0.537 | 0.450 | 0.087 | 0.002 | 0.197 | 0.054 | -0.009 | 0.126 | 0.119 | -0.006 | 0.269 |
| majority | 0.500 | without 16 | 1 | 1.000 | 0.673 | 0.604 | 0.068 | 0.001 | 0.143 | 0.060 | 0.000 | 0.140 | 0.076 | -0.014 | 0.191 |
| majority | 0.500 | without 16 | 0.75 | 0.750 | 0.632 | 0.563 | 0.069 | -0.003 | 0.164 | 0.044 | -0.009 | 0.117 | 0.094 | -0.014 | 0.236 |
| majority | 0.500 | without 16 | 0.5 | 0.500 | 0.568 | 0.477 | 0.091 | -0.065 | 0.182 | 0.059 | -0.068 | 0.107 | 0.122 | -0.078 | 0.258 |
| majority | 0.500 | without 41 | lowest_realised | 0.449 | 0.535 | 0.457 | 0.078 | -0.001 | 0.222 | 0.107 | -0.001 | 0.271 | 0.033 | -0.017 | 0.119 |
| majority | 0.500 | without 41 | 1 | 1.000 | 0.668 | 0.633 | 0.035 | -0.001 | 0.081 | 0.053 | 0.002 | 0.119 | 0.005 | -0.019 | 0.039 |
| majority | 0.500 | without 41 | 0.75 | 0.750 | 0.629 | 0.595 | 0.034 | -0.007 | 0.116 | 0.052 | -0.007 | 0.159 | 0.005 | -0.023 | 0.050 |
| majority | 0.500 | without 41 | 0.5 | 0.500 | 0.558 | 0.483 | 0.075 | -0.093 | 0.165 | 0.107 | -0.081 | 0.207 | 0.024 | -0.111 | 0.075 |
| majority | 0.500 | without 16 and 41 | lowest_realised | 0.437 | 0.538 | 0.495 | 0.043 | -0.011 | 0.109 | 0.056 | -0.015 | 0.137 | 0.028 | -0.020 | 0.091 |
| majority | 0.500 | without 16 and 41 | 1 | 1.000 | 0.651 | 0.619 | 0.031 | -0.006 | 0.080 | 0.054 | -0.005 | 0.131 | 0.005 | -0.019 | 0.037 |
| majority | 0.500 | without 16 and 41 | 0.75 | 0.750 | 0.614 | 0.591 | 0.023 | -0.013 | 0.075 | 0.039 | -0.017 | 0.114 | 0.005 | -0.022 | 0.045 |
| majority | 0.500 | without 16 and 41 | 0.5 | 0.500 | 0.558 | 0.518 | 0.041 | -0.083 | 0.082 | 0.059 | -0.072 | 0.109 | 0.020 | -0.100 | 0.061 |
| published | 1.000 | all patients | lowest_realised | 0.938 | 0.792 | 0.748 | 0.044 | -0.014 | 0.098 | 0.055 | -0.019 | 0.114 | 0.033 | -0.025 | 0.098 |
| published | 1.000 | all patients | 1 | 1.000 | 0.804 | 0.756 | 0.048 | -0.010 | 0.095 | 0.065 | -0.014 | 0.138 | 0.032 | -0.023 | 0.096 |
| published | 1.000 | all patients | 0.75 | 0.750 | 0.751 | 0.716 | 0.034 | -0.051 | 0.104 | 0.025 | -0.073 | 0.107 | 0.043 | -0.043 | 0.134 |
| published | 1.000 | all patients | 0.5 | 0.500 | 0.675 | 0.650 | 0.026 | -0.168 | 0.111 | -0.006 | -0.226 | 0.073 | 0.054 | -0.133 | 0.153 |
| published | 1.000 | without 16 | lowest_realised | 0.943 | 0.794 | 0.752 | 0.042 | -0.019 | 0.099 | 0.052 | -0.028 | 0.123 | 0.033 | -0.024 | 0.099 |
| published | 1.000 | without 16 | 1 | 1.000 | 0.804 | 0.759 | 0.045 | -0.015 | 0.095 | 0.060 | -0.024 | 0.134 | 0.032 | -0.023 | 0.098 |
| published | 1.000 | without 16 | 0.75 | 0.750 | 0.752 | 0.719 | 0.033 | -0.055 | 0.104 | 0.020 | -0.069 | 0.109 | 0.043 | -0.044 | 0.133 |
| published | 1.000 | without 16 | 0.5 | 0.500 | 0.680 | 0.656 | 0.025 | -0.159 | 0.109 | -0.011 | -0.219 | 0.066 | 0.054 | -0.127 | 0.151 |
| published | 1.000 | without 41 | lowest_realised | 0.960 | 0.780 | 0.760 | 0.020 | -0.023 | 0.058 | 0.045 | -0.032 | 0.110 | -0.008 | -0.031 | 0.000 |
| published | 1.000 | without 41 | 1 | 1.000 | 0.787 | 0.763 | 0.024 | -0.019 | 0.070 | 0.051 | -0.025 | 0.121 | -0.007 | -0.029 | 0.002 |
| published | 1.000 | without 41 | 0.75 | 0.750 | 0.742 | 0.742 | -0.001 | -0.066 | 0.049 | 0.015 | -0.084 | 0.094 | -0.018 | -0.053 | 0.000 |
| published | 1.000 | without 41 | 0.5 | 0.500 | 0.683 | 0.700 | -0.017 | -0.166 | 0.029 | -0.016 | -0.241 | 0.060 | -0.018 | -0.111 | 0.005 |
| published | 1.000 | without 16 and 41 | lowest_realised | 0.965 | 0.782 | 0.764 | 0.017 | -0.025 | 0.060 | 0.042 | -0.040 | 0.115 | -0.008 | -0.030 | 0.000 |
| published | 1.000 | without 16 and 41 | 1 | 1.000 | 0.787 | 0.767 | 0.020 | -0.025 | 0.064 | 0.046 | -0.036 | 0.114 | -0.007 | -0.031 | 0.002 |
| published | 1.000 | without 16 and 41 | 0.75 | 0.750 | 0.743 | 0.748 | -0.005 | -0.062 | 0.048 | 0.008 | -0.092 | 0.097 | -0.018 | -0.050 | 0.000 |
| published | 1.000 | without 16 and 41 | 0.5 | 0.500 | 0.690 | 0.711 | -0.020 | -0.160 | 0.023 | -0.023 | -0.237 | 0.052 | -0.018 | -0.102 | 0.003 |
| published | 0.500 | all patients | lowest_realised | 0.459 | 0.691 | 0.618 | 0.073 | -0.058 | 0.203 | 0.020 | -0.105 | 0.127 | 0.120 | -0.030 | 0.283 |
| published | 0.500 | all patients | 1 | 1.000 | 0.817 | 0.754 | 0.062 | -0.002 | 0.133 | 0.074 | -0.010 | 0.133 | 0.052 | -0.003 | 0.160 |
| published | 0.500 | all patients | 0.75 | 0.750 | 0.784 | 0.701 | 0.083 | -0.017 | 0.171 | 0.056 | -0.052 | 0.131 | 0.107 | -0.006 | 0.231 |
| published | 0.500 | all patients | 0.5 | 0.500 | 0.709 | 0.638 | 0.071 | -0.056 | 0.189 | 0.017 | -0.099 | 0.114 | 0.120 | -0.032 | 0.264 |
| published | 0.500 | without 16 | lowest_realised | 0.462 | 0.701 | 0.626 | 0.075 | -0.054 | 0.212 | 0.021 | -0.113 | 0.120 | 0.120 | -0.029 | 0.286 |
| published | 0.500 | without 16 | 1 | 1.000 | 0.819 | 0.757 | 0.062 | -0.004 | 0.137 | 0.073 | -0.016 | 0.139 | 0.053 | -0.003 | 0.163 |
| published | 0.500 | without 16 | 0.75 | 0.750 | 0.787 | 0.703 | 0.084 | -0.021 | 0.174 | 0.057 | -0.054 | 0.138 | 0.108 | -0.007 | 0.230 |
| published | 0.500 | without 16 | 0.5 | 0.500 | 0.717 | 0.643 | 0.074 | -0.062 | 0.188 | 0.019 | -0.110 | 0.117 | 0.120 | -0.037 | 0.269 |
| published | 0.500 | without 41 | lowest_realised | 0.470 | 0.687 | 0.683 | 0.004 | -0.074 | 0.072 | 0.012 | -0.118 | 0.122 | -0.004 | -0.041 | 0.022 |
| published | 0.500 | without 41 | 1 | 1.000 | 0.797 | 0.765 | 0.033 | -0.012 | 0.075 | 0.061 | -0.027 | 0.127 | 0.000 | -0.007 | 0.003 |
| published | 0.500 | without 41 | 0.75 | 0.750 | 0.768 | 0.741 | 0.027 | -0.033 | 0.074 | 0.048 | -0.065 | 0.125 | 0.003 | -0.016 | 0.013 |
| published | 0.500 | without 41 | 0.5 | 0.500 | 0.699 | 0.694 | 0.005 | -0.075 | 0.070 | 0.011 | -0.117 | 0.112 | -0.003 | -0.049 | 0.020 |
| published | 0.500 | without 16 and 41 | lowest_realised | 0.472 | 0.700 | 0.696 | 0.004 | -0.072 | 0.068 | 0.012 | -0.131 | 0.115 | -0.004 | -0.042 | 0.020 |
| published | 0.500 | without 16 and 41 | 1 | 1.000 | 0.800 | 0.769 | 0.031 | -0.015 | 0.075 | 0.060 | -0.036 | 0.130 | 0.000 | -0.007 | 0.003 |
| published | 0.500 | without 16 and 41 | 0.75 | 0.750 | 0.771 | 0.745 | 0.026 | -0.037 | 0.078 | 0.048 | -0.076 | 0.132 | 0.003 | -0.015 | 0.013 |
| published | 0.500 | without 16 and 41 | 0.5 | 0.500 | 0.709 | 0.704 | 0.005 | -0.072 | 0.072 | 0.012 | -0.125 | 0.119 | -0.003 | -0.048 | 0.019 |

## Selected operating points

| protocol | fa_target | exclusion | sensitivity_arm | sensitivity_ref | sensitivity_short_arm | sensitivity_short_ref | sensitivity_long_arm | sensitivity_long_ref | fa_per_h_arm | fa_per_h_ref | d_sensitivity | d_sensitivity_ci_low | d_sensitivity_ci_high |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| majority | 1.000 | all patients | 0.650 | 0.626 | 0.468 | 0.450 | 0.888 | 0.855 | 1.012 | 0.985 | 0.024 | -0.017 | 0.070 |
| majority | 1.000 | without 16 | 0.628 | 0.604 | 0.356 | 0.341 | 0.888 | 0.855 | 1.009 | 0.981 | 0.024 | -0.023 | 0.078 |
| majority | 1.000 | without 41 | 0.643 | 0.638 | 0.476 | 0.461 | 0.902 | 0.914 | 1.037 | 1.009 | 0.004 | -0.022 | 0.036 |
| majority | 1.000 | without 16 and 41 | 0.616 | 0.616 | 0.364 | 0.354 | 0.902 | 0.914 | 1.035 | 1.006 | 0.000 | -0.027 | 0.038 |
| majority | 0.500 | all patients | 0.535 | 0.457 | 0.324 | 0.263 | 0.808 | 0.710 | 0.438 | 0.511 | 0.077 | -0.000 | 0.153 |
| majority | 0.500 | without 16 | 0.537 | 0.473 | 0.254 | 0.224 | 0.808 | 0.710 | 0.426 | 0.491 | 0.064 | -0.011 | 0.156 |
| majority | 0.500 | without 41 | 0.535 | 0.494 | 0.332 | 0.269 | 0.851 | 0.845 | 0.449 | 0.523 | 0.040 | -0.012 | 0.084 |
| majority | 0.500 | without 16 and 41 | 0.538 | 0.519 | 0.263 | 0.232 | 0.851 | 0.845 | 0.437 | 0.503 | 0.019 | -0.020 | 0.060 |
| published | 1.000 | all patients | 0.794 | 0.748 | 0.605 | 0.548 | 0.965 | 0.931 | 0.948 | 0.938 | 0.045 | -0.008 | 0.091 |
| published | 1.000 | without 16 | 0.796 | 0.752 | 0.593 | 0.538 | 0.965 | 0.931 | 0.953 | 0.943 | 0.044 | -0.013 | 0.093 |
| published | 1.000 | without 41 | 0.782 | 0.760 | 0.612 | 0.565 | 0.977 | 0.984 | 0.970 | 0.960 | 0.022 | -0.016 | 0.060 |
| published | 1.000 | without 16 and 41 | 0.783 | 0.764 | 0.600 | 0.556 | 0.977 | 0.984 | 0.975 | 0.965 | 0.019 | -0.020 | 0.059 |
| published | 0.500 | all patients | 0.691 | 0.642 | 0.446 | 0.459 | 0.913 | 0.809 | 0.459 | 0.509 | 0.048 | -0.045 | 0.148 |
| published | 0.500 | without 16 | 0.701 | 0.648 | 0.448 | 0.455 | 0.913 | 0.809 | 0.462 | 0.512 | 0.053 | -0.045 | 0.160 |
| published | 0.500 | without 41 | 0.687 | 0.702 | 0.449 | 0.469 | 0.961 | 0.969 | 0.470 | 0.521 | -0.015 | -0.059 | 0.021 |
| published | 0.500 | without 16 and 41 | 0.700 | 0.711 | 0.452 | 0.467 | 0.961 | 0.969 | 0.472 | 0.524 | -0.011 | -0.058 | 0.023 |

## Per fold

| arm | reference | protocol | fa_target | fold | n_events | n_detected_arm | n_detected_ref | fa_per_h_arm | fa_per_h_ref |
|---|---|---|---|---|---|---|---|---|---|
| T-B | T-BD | majority | 1.000 | 0 | 52 | 30 | 28 | 0.556 | 0.513 |
| T-B | T-BD | majority | 1.000 | 1 | 60 | 34 | 35 | 1.387 | 1.572 |
| T-B | T-BD | majority | 1.000 | 2 | 66 | 48 | 49 | 1.309 | 1.115 |
| T-B | T-BD | majority | 1.000 | 3 | 151 | 92 | 80 | 0.321 | 0.361 |
| T-B | T-BD | majority | 1.000 | 4 | 163 | 116 | 116 | 1.727 | 1.570 |
| T-B | T-BD | majority | 0.500 | 0 | 52 | 23 | 22 | 0.471 | 0.471 |
| T-B | T-BD | majority | 0.500 | 1 | 60 | 33 | 32 | 1.156 | 1.295 |
| T-B | T-BD | majority | 0.500 | 2 | 66 | 41 | 44 | 0.291 | 0.388 |
| T-B | T-BD | majority | 0.500 | 3 | 151 | 76 | 46 | 0.040 | 0.000 |
| T-B | T-BD | majority | 0.500 | 4 | 163 | 90 | 81 | 0.262 | 0.471 |
| T-B | T-BD | published | 1.000 | 0 | 36 | 29 | 28 | 0.458 | 0.549 |
| T-B | T-BD | published | 1.000 | 1 | 27 | 23 | 23 | 1.455 | 1.455 |
| T-B | T-BD | published | 1.000 | 2 | 29 | 22 | 23 | 0.790 | 0.684 |
| T-B | T-BD | published | 1.000 | 3 | 143 | 114 | 99 | 0.514 | 0.471 |
| T-B | T-BD | published | 1.000 | 4 | 95 | 74 | 74 | 1.804 | 1.804 |
| T-B | T-BD | published | 0.500 | 0 | 36 | 24 | 26 | 0.183 | 0.321 |
| T-B | T-BD | published | 0.500 | 1 | 27 | 23 | 23 | 1.305 | 0.903 |
| T-B | T-BD | published | 0.500 | 2 | 29 | 22 | 22 | 0.158 | 0.368 |
| T-B | T-BD | published | 0.500 | 3 | 143 | 92 | 72 | 0.086 | 0.171 |
| T-B | T-BD | published | 0.500 | 4 | 95 | 67 | 69 | 0.684 | 0.933 |

## Influence

| arm | reference | protocol | fa_target | net_detected | n_patients_gain | n_patients_loss | sign_test_p | top_patient | top_patient_share | top3_share | min_d_sensitivity_leave_one_out | label |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| T-B | T-BD | majority | 1.000 | 12 | 4 | 6 | 0.754 | 41 | 0.833 | 1.417 | 0.004 | RETROSPECTIVE, post hoc comparison on the patients that suggested it; patient-cross-fitted, not strictly nested; not independent confirmation |
| T-B | T-BD | majority | 0.500 | 38 | 9 | 8 | 1.000 | 41 | 0.526 | 0.947 | 0.040 | RETROSPECTIVE, post hoc comparison on the patients that suggested it; patient-cross-fitted, not strictly nested; not independent confirmation |
| T-B | T-BD | published | 1.000 | 15 | 6 | 4 | 0.754 | 41 | 0.600 | 1.067 | 0.022 | RETROSPECTIVE, post hoc comparison on the patients that suggested it; patient-cross-fitted, not strictly nested; not independent confirmation |
| T-B | T-BD | published | 0.500 | 16 | 4 | 6 | 0.754 | 41 | 1.250 | 1.500 | -0.015 | RETROSPECTIVE, post hoc comparison on the patients that suggested it; patient-cross-fitted, not strictly nested; not independent confirmation |

## Duration and agreement

| arm | reference | protocol | fa_target | dimension | level | n_events | n_detected_arm | n_detected_ref | n_patients |
|---|---|---|---|---|---|---|---|---|---|
| T-B | T-BD | majority | 1.000 | duration_bin | <30 s | 186 | 76 | 70 | 25 |
| T-B | T-BD | majority | 1.000 | duration_bin | 30-60 s | 92 | 54 | 55 | 28 |
| T-B | T-BD | majority | 1.000 | duration_bin | 60-120 s | 93 | 78 | 80 | 23 |
| T-B | T-BD | majority | 1.000 | duration_bin | 120-180 s | 55 | 49 | 42 | 20 |
| T-B | T-BD | majority | 1.000 | duration_bin | 180+ s | 66 | 63 | 61 | 23 |
| T-B | T-BD | majority | 1.000 | agreement | 2 of 3 only | 192 | 104 | 100 | 29 |
| T-B | T-BD | majority | 1.000 | agreement | mostly all 3 (>50%) | 279 | 207 | 201 | 37 |
| T-B | T-BD | majority | 1.000 | agreement | partly all 3 (<=50%) | 21 | 9 | 7 | 9 |
| T-B | T-BD | majority | 0.500 | duration_bin | <30 s | 186 | 52 | 33 | 25 |
| T-B | T-BD | majority | 0.500 | duration_bin | 30-60 s | 92 | 38 | 40 | 28 |
| T-B | T-BD | majority | 0.500 | duration_bin | 60-120 s | 93 | 70 | 66 | 23 |
| T-B | T-BD | majority | 0.500 | duration_bin | 120-180 s | 55 | 43 | 34 | 20 |
| T-B | T-BD | majority | 0.500 | duration_bin | 180+ s | 66 | 60 | 52 | 23 |
| T-B | T-BD | majority | 0.500 | agreement | 2 of 3 only | 192 | 78 | 65 | 29 |
| T-B | T-BD | majority | 0.500 | agreement | mostly all 3 (>50%) | 279 | 177 | 154 | 37 |
| T-B | T-BD | majority | 0.500 | agreement | partly all 3 (<=50%) | 21 | 8 | 6 | 9 |
| T-B | T-BD | published | 1.000 | duration_bin | <30 s | 102 | 55 | 47 | 16 |
| T-B | T-BD | published | 1.000 | duration_bin | 30-60 s | 55 | 40 | 39 | 18 |
| T-B | T-BD | published | 1.000 | duration_bin | 60-120 s | 72 | 67 | 65 | 19 |
| T-B | T-BD | published | 1.000 | duration_bin | 120-180 s | 43 | 42 | 39 | 12 |
| T-B | T-BD | published | 1.000 | duration_bin | 180+ s | 58 | 58 | 57 | 21 |
| T-B | T-BD | published | 1.000 | agreement | mostly all 3 (>50%) | 330 | 262 | 247 | 39 |
| T-B | T-BD | published | 0.500 | duration_bin | <30 s | 102 | 38 | 37 | 16 |
| T-B | T-BD | published | 0.500 | duration_bin | 30-60 s | 55 | 32 | 35 | 18 |
| T-B | T-BD | published | 0.500 | duration_bin | 60-120 s | 72 | 64 | 58 | 19 |
| T-B | T-BD | published | 0.500 | duration_bin | 120-180 s | 43 | 37 | 28 | 12 |
| T-B | T-BD | published | 0.500 | duration_bin | 180+ s | 58 | 57 | 54 | 21 |
| T-B | T-BD | published | 0.500 | agreement | mostly all 3 (>50%) | 330 | 228 | 212 | 39 |

## 2 x 2 block design

| protocol | fa_target | model | B | D | fold | n_events | n_detected | fa_per_h | auroc | auprc |
|---|---|---|---|---|---|---|---|---|---|---|
| majority | 1.000 | C1 | 0 | 0 | 0 | 52 | 26 | 1.027 | 0.926 | 0.752 |
| majority | 1.000 | C1 | 0 | 0 | 1 | 60 | 35 | 1.757 | 0.874 | 0.557 |
| majority | 1.000 | C1 | 0 | 0 | 2 | 66 | 30 | 0.679 | 0.872 | 0.599 |
| majority | 1.000 | C1 | 0 | 0 | 3 | 151 | 88 | 0.361 | 0.882 | 0.797 |
| majority | 1.000 | C1 | 0 | 0 | 4 | 163 | 54 | 1.099 | 0.875 | 0.723 |
| majority | 1.000 | T-B | 1 | 0 | 0 | 52 | 30 | 0.556 | 0.936 | 0.763 |
| majority | 1.000 | T-B | 1 | 0 | 1 | 60 | 34 | 1.387 | 0.915 | 0.656 |
| majority | 1.000 | T-B | 1 | 0 | 2 | 66 | 48 | 1.309 | 0.914 | 0.735 |
| majority | 1.000 | T-B | 1 | 0 | 3 | 151 | 92 | 0.321 | 0.914 | 0.834 |
| majority | 1.000 | T-B | 1 | 0 | 4 | 163 | 116 | 1.727 | 0.924 | 0.824 |
| majority | 1.000 | T-D | 0 | 1 | 0 | 52 | 25 | 0.899 | 0.931 | 0.768 |
| majority | 1.000 | T-D | 0 | 1 | 1 | 60 | 33 | 1.064 | 0.882 | 0.555 |
| majority | 1.000 | T-D | 0 | 1 | 2 | 66 | 36 | 0.582 | 0.912 | 0.716 |
| majority | 1.000 | T-D | 0 | 1 | 3 | 151 | 93 | 0.160 | 0.898 | 0.820 |
| majority | 1.000 | T-D | 0 | 1 | 4 | 163 | 75 | 2.198 | 0.884 | 0.746 |
| majority | 1.000 | T-BD | 1 | 1 | 0 | 52 | 28 | 0.513 | 0.942 | 0.790 |
| majority | 1.000 | T-BD | 1 | 1 | 1 | 60 | 35 | 1.572 | 0.904 | 0.628 |
| majority | 1.000 | T-BD | 1 | 1 | 2 | 66 | 49 | 1.115 | 0.925 | 0.781 |
| majority | 1.000 | T-BD | 1 | 1 | 3 | 151 | 80 | 0.361 | 0.909 | 0.829 |
| majority | 1.000 | T-BD | 1 | 1 | 4 | 163 | 116 | 1.570 | 0.925 | 0.827 |
| majority | 0.500 | C1 | 0 | 0 | 0 | 52 | 20 | 0.556 | 0.926 | 0.752 |
| majority | 0.500 | C1 | 0 | 0 | 1 | 60 | 30 | 1.480 | 0.874 | 0.557 |
| majority | 0.500 | C1 | 0 | 0 | 2 | 66 | 20 | 0.194 | 0.872 | 0.599 |
| majority | 0.500 | C1 | 0 | 0 | 3 | 151 | 77 | 0.120 | 0.882 | 0.797 |
| majority | 0.500 | C1 | 0 | 0 | 4 | 163 | 51 | 0.262 | 0.875 | 0.723 |
| majority | 0.500 | T-B | 1 | 0 | 0 | 52 | 23 | 0.471 | 0.936 | 0.763 |
| majority | 0.500 | T-B | 1 | 0 | 1 | 60 | 33 | 1.156 | 0.915 | 0.656 |
| majority | 0.500 | T-B | 1 | 0 | 2 | 66 | 41 | 0.291 | 0.914 | 0.735 |
| majority | 0.500 | T-B | 1 | 0 | 3 | 151 | 76 | 0.040 | 0.914 | 0.834 |
| majority | 0.500 | T-B | 1 | 0 | 4 | 163 | 90 | 0.262 | 0.924 | 0.824 |
| majority | 0.500 | T-D | 0 | 1 | 0 | 52 | 21 | 0.428 | 0.931 | 0.768 |
| majority | 0.500 | T-D | 0 | 1 | 1 | 60 | 28 | 1.017 | 0.882 | 0.555 |
| majority | 0.500 | T-D | 0 | 1 | 2 | 66 | 22 | 0.048 | 0.912 | 0.716 |
| majority | 0.500 | T-D | 0 | 1 | 3 | 151 | 60 | 0.040 | 0.898 | 0.820 |
| majority | 0.500 | T-D | 0 | 1 | 4 | 163 | 54 | 0.890 | 0.884 | 0.746 |
| majority | 0.500 | T-BD | 1 | 1 | 0 | 52 | 22 | 0.471 | 0.942 | 0.790 |
| majority | 0.500 | T-BD | 1 | 1 | 1 | 60 | 32 | 1.295 | 0.904 | 0.628 |
| majority | 0.500 | T-BD | 1 | 1 | 2 | 66 | 44 | 0.388 | 0.925 | 0.781 |
| majority | 0.500 | T-BD | 1 | 1 | 3 | 151 | 46 | 0.000 | 0.909 | 0.829 |
| majority | 0.500 | T-BD | 1 | 1 | 4 | 163 | 81 | 0.471 | 0.925 | 0.827 |
| published | 1.000 | C1 | 0 | 0 | 0 | 36 | 27 | 0.962 | 0.926 | 0.752 |
| published | 1.000 | C1 | 0 | 0 | 1 | 27 | 23 | 1.555 | 0.874 | 0.557 |
| published | 1.000 | C1 | 0 | 0 | 2 | 29 | 22 | 0.632 | 0.872 | 0.599 |
| published | 1.000 | C1 | 0 | 0 | 3 | 143 | 116 | 0.300 | 0.882 | 0.797 |
| published | 1.000 | C1 | 0 | 0 | 4 | 95 | 61 | 1.369 | 0.875 | 0.723 |
| published | 1.000 | T-B | 1 | 0 | 0 | 36 | 29 | 0.458 | 0.936 | 0.763 |
| published | 1.000 | T-B | 1 | 0 | 1 | 27 | 23 | 1.455 | 0.915 | 0.656 |
| published | 1.000 | T-B | 1 | 0 | 2 | 29 | 22 | 0.790 | 0.914 | 0.735 |
| published | 1.000 | T-B | 1 | 0 | 3 | 143 | 114 | 0.514 | 0.914 | 0.834 |
| published | 1.000 | T-B | 1 | 0 | 4 | 95 | 74 | 1.804 | 0.924 | 0.824 |
| published | 1.000 | T-D | 0 | 1 | 0 | 36 | 26 | 1.099 | 0.931 | 0.768 |
| published | 1.000 | T-D | 0 | 1 | 1 | 27 | 23 | 1.204 | 0.882 | 0.555 |
| published | 1.000 | T-D | 0 | 1 | 2 | 29 | 22 | 0.526 | 0.912 | 0.716 |
| published | 1.000 | T-D | 0 | 1 | 3 | 143 | 102 | 0.300 | 0.898 | 0.820 |
| published | 1.000 | T-D | 0 | 1 | 4 | 95 | 64 | 1.680 | 0.884 | 0.746 |
| published | 1.000 | T-BD | 1 | 1 | 0 | 36 | 28 | 0.549 | 0.942 | 0.790 |
| published | 1.000 | T-BD | 1 | 1 | 1 | 27 | 23 | 1.455 | 0.904 | 0.628 |
| published | 1.000 | T-BD | 1 | 1 | 2 | 29 | 23 | 0.684 | 0.925 | 0.781 |
| published | 1.000 | T-BD | 1 | 1 | 3 | 143 | 99 | 0.471 | 0.909 | 0.829 |
| published | 1.000 | T-BD | 1 | 1 | 4 | 95 | 74 | 1.804 | 0.925 | 0.827 |
| published | 0.500 | C1 | 0 | 0 | 0 | 36 | 19 | 0.504 | 0.926 | 0.752 |
| published | 0.500 | C1 | 0 | 0 | 1 | 27 | 23 | 1.756 | 0.874 | 0.557 |
| published | 0.500 | C1 | 0 | 0 | 2 | 29 | 18 | 0.263 | 0.872 | 0.599 |
| published | 0.500 | C1 | 0 | 0 | 3 | 143 | 78 | 0.171 | 0.882 | 0.797 |
| published | 0.500 | C1 | 0 | 0 | 4 | 95 | 57 | 0.373 | 0.875 | 0.723 |
| published | 0.500 | T-B | 1 | 0 | 0 | 36 | 24 | 0.183 | 0.936 | 0.763 |
| published | 0.500 | T-B | 1 | 0 | 1 | 27 | 23 | 1.305 | 0.915 | 0.656 |
| published | 0.500 | T-B | 1 | 0 | 2 | 29 | 22 | 0.158 | 0.914 | 0.735 |
| published | 0.500 | T-B | 1 | 0 | 3 | 143 | 92 | 0.086 | 0.914 | 0.834 |
| published | 0.500 | T-B | 1 | 0 | 4 | 95 | 67 | 0.684 | 0.924 | 0.824 |
| published | 0.500 | T-D | 0 | 1 | 0 | 36 | 20 | 0.412 | 0.931 | 0.768 |
| published | 0.500 | T-D | 0 | 1 | 1 | 27 | 23 | 0.953 | 0.882 | 0.555 |
| published | 0.500 | T-D | 0 | 1 | 2 | 29 | 21 | 0.211 | 0.912 | 0.716 |
| published | 0.500 | T-D | 0 | 1 | 3 | 143 | 79 | 0.086 | 0.898 | 0.820 |
| published | 0.500 | T-D | 0 | 1 | 4 | 95 | 58 | 0.995 | 0.884 | 0.746 |
| published | 0.500 | T-BD | 1 | 1 | 0 | 36 | 26 | 0.321 | 0.942 | 0.790 |
| published | 0.500 | T-BD | 1 | 1 | 1 | 27 | 23 | 0.903 | 0.904 | 0.628 |
| published | 0.500 | T-BD | 1 | 1 | 2 | 29 | 22 | 0.368 | 0.925 | 0.781 |
| published | 0.500 | T-BD | 1 | 1 | 3 | 143 | 72 | 0.171 | 0.909 | 0.829 |
| published | 0.500 | T-BD | 1 | 1 | 4 | 95 | 69 | 0.933 | 0.925 | 0.827 |
