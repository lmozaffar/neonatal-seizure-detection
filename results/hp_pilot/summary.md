# Phase 3 Stage 1: C/gamma pilot

**EXPLORATORY SCREENING, NOT A PERFORMANCE ESTIMATE: threshold and postprocessing selection is not fully nested, so these results only compare configurations.**

Each config is compared with its own arm's default on inner folds 1-4. Fold 0 was not used. Patient 16 is excluded from reporting only; selected thresholds are unchanged.

| arm | config | protocol | fa_target | patient_set | sensitivity_config | sensitivity_default | d_sensitivity_ci_low | d_sensitivity_ci_high | sensitivity_short_config | sensitivity_short_default | d_sensitivity_short_ci_low | d_sensitivity_short_ci_high | fa_per_h_config | fa_per_h_default | gate_passed |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A1 | c0p3_gscale | majority | 1 | all | 0.411 | 0.409 | -0.023 | 0.04 | 0.266 | 0.273 | -0.044 | 0.056 | 1.101 | 0.962 | False |
| A1 | c0p3_gscale | majority | 1 | without_patient_16 | 0.403 | 0.392 | -0.019 | 0.049 | 0.191 | 0.186 | -0.045 | 0.065 | 1.051 | 0.921 |  |
| A1 | c3p0_gscale | majority | 1 | all | 0.402 | 0.409 | -0.086 | 0.088 | 0.23 | 0.273 | -0.111 | 0.068 | 1.135 | 0.962 | False |
| A1 | c3p0_gscale | majority | 1 | without_patient_16 | 0.414 | 0.392 | -0.08 | 0.096 | 0.186 | 0.186 | -0.098 | 0.088 | 1.098 | 0.921 |  |
| A1 | c1p0_g0p3 | majority | 1 | all | 0.423 | 0.409 | -0.038 | 0.069 | 0.254 | 0.273 | -0.078 | 0.069 | 0.985 | 0.962 | False |
| A1 | c1p0_g0p3 | majority | 1 | without_patient_16 | 0.433 | 0.392 | 0.003 | 0.078 | 0.208 | 0.186 | -0.036 | 0.086 | 0.921 | 0.921 |  |
| A1 | c3p0_g0p3 | majority | 1 | all | 0.407 | 0.409 | -0.032 | 0.034 | 0.254 | 0.273 | -0.059 | 0.04 | 0.788 | 0.962 | False |
| A1 | c3p0_g0p3 | majority | 1 | without_patient_16 | 0.403 | 0.392 | -0.017 | 0.041 | 0.186 | 0.186 | -0.053 | 0.054 | 0.709 | 0.921 |  |
| C1 | c0p3_gscale | majority | 1 | all | 0.423 | 0.5 | -0.123 | -0.017 | 0.188 | 0.262 | -0.129 | 0.012 | 0.996 | 1.193 | False |
| C1 | c0p3_gscale | majority | 1 | without_patient_16 | 0.499 | 0.553 | -0.099 | -0.006 | 0.246 | 0.273 | -0.073 | 0.025 | 0.98 | 1.134 |  |
| C1 | c3p0_gscale | majority | 1 | all | 0.495 | 0.5 | -0.037 | 0.032 | 0.262 | 0.262 | -0.041 | 0.068 | 0.996 | 1.193 | False |
| C1 | c3p0_gscale | majority | 1 | without_patient_16 | 0.559 | 0.553 | -0.031 | 0.042 | 0.295 | 0.273 | -0.037 | 0.086 | 0.921 | 1.134 |  |
| C1 | c1p0_g0p3 | majority | 1 | all | 0.423 | 0.5 | -0.154 | 0.028 | 0.195 | 0.262 | -0.154 | 0.061 | 1.193 | 1.193 | False |
| C1 | c1p0_g0p3 | majority | 1 | without_patient_16 | 0.507 | 0.553 | -0.129 | 0.045 | 0.273 | 0.273 | -0.08 | 0.071 | 1.181 | 1.134 |  |
| C1 | c3p0_g0p3 | majority | 1 | all | 0.461 | 0.5 | -0.099 | 0.045 | 0.23 | 0.262 | -0.109 | 0.079 | 0.996 | 1.193 | False |
| C1 | c3p0_g0p3 | majority | 1 | without_patient_16 | 0.542 | 0.553 | -0.069 | 0.062 | 0.301 | 0.273 | -0.046 | 0.095 | 0.98 | 1.134 |  |
| A1 | c0p3_gscale | majority | 0.5 | all | 0.311 | 0.3 | -0.028 | 0.048 | 0.148 | 0.129 | -0.02 | 0.043 | 0.591 | 0.753 | None |
| A1 | c0p3_gscale | majority | 0.5 | without_patient_16 | 0.324 | 0.322 | -0.034 | 0.049 | 0.109 | 0.104 | -0.03 | 0.038 | 0.496 | 0.685 |  |
| A1 | c3p0_gscale | majority | 0.5 | all | 0.255 | 0.3 | -0.084 | 0.004 | 0.082 | 0.129 | -0.099 | 0.019 | 0.614 | 0.753 | None |
| A1 | c3p0_gscale | majority | 0.5 | without_patient_16 | 0.297 | 0.322 | -0.059 | 0.013 | 0.098 | 0.104 | -0.041 | 0.027 | 0.614 | 0.685 |  |
| A1 | c1p0_g0p3 | majority | 0.5 | all | 0.245 | 0.3 | -0.097 | -0.005 | 0.074 | 0.129 | -0.102 | 0.014 | 0.533 | 0.753 | None |
| A1 | c1p0_g0p3 | majority | 0.5 | without_patient_16 | 0.286 | 0.322 | -0.08 | 0.004 | 0.087 | 0.104 | -0.059 | 0.028 | 0.508 | 0.685 |  |
| A1 | c3p0_g0p3 | majority | 0.5 | all | 0.261 | 0.3 | -0.077 | 0.003 | 0.102 | 0.129 | -0.057 | 0.02 | 0.521 | 0.753 | None |
| A1 | c3p0_g0p3 | majority | 0.5 | without_patient_16 | 0.292 | 0.322 | -0.076 | 0.011 | 0.098 | 0.104 | -0.036 | 0.032 | 0.52 | 0.685 |  |
| C1 | c0p3_gscale | majority | 0.5 | all | 0.323 | 0.345 | -0.075 | 0.016 | 0.105 | 0.105 | -0.033 | 0.029 | 0.695 | 0.637 | None |
| C1 | c0p3_gscale | majority | 0.5 | without_patient_16 | 0.387 | 0.414 | -0.083 | 0.018 | 0.148 | 0.148 | -0.043 | 0.036 | 0.709 | 0.65 |  |
| C1 | c3p0_gscale | majority | 0.5 | all | 0.38 | 0.345 | 0.011 | 0.06 | 0.137 | 0.105 | 0.013 | 0.063 | 0.73 | 0.637 | None |
| C1 | c3p0_gscale | majority | 0.5 | without_patient_16 | 0.452 | 0.414 | 0.01 | 0.064 | 0.186 | 0.148 | 0.011 | 0.071 | 0.744 | 0.65 |  |
| C1 | c1p0_g0p3 | majority | 0.5 | all | 0.352 | 0.345 | -0.058 | 0.076 | 0.148 | 0.105 | -0.016 | 0.135 | 0.857 | 0.637 | None |
| C1 | c1p0_g0p3 | majority | 0.5 | without_patient_16 | 0.422 | 0.414 | -0.064 | 0.086 | 0.208 | 0.148 | -0.023 | 0.16 | 0.874 | 0.65 |  |
| C1 | c3p0_g0p3 | majority | 0.5 | all | 0.373 | 0.345 | -0.016 | 0.086 | 0.152 | 0.105 | 0 | 0.136 | 0.707 | 0.637 | None |
| C1 | c3p0_g0p3 | majority | 0.5 | without_patient_16 | 0.447 | 0.414 | -0.017 | 0.096 | 0.213 | 0.148 | 0 | 0.163 | 0.709 | 0.65 |  |
| A1 | c0p3_gscale | published | 1 | all | 0.507 | 0.531 | -0.043 | 0.003 | 0.292 | 0.319 | -0.07 | 0.014 | 0.843 | 1.009 | None |
| A1 | c0p3_gscale | published | 1 | without_patient_16 | 0.5 | 0.521 | -0.039 | 0.006 | 0.258 | 0.28 | -0.066 | 0.021 | 0.835 | 1.015 |  |
| A1 | c3p0_gscale | published | 1 | all | 0.514 | 0.531 | -0.098 | 0.046 | 0.285 | 0.319 | -0.172 | 0.066 | 1.009 | 1.009 | None |
| A1 | c3p0_gscale | published | 1 | without_patient_16 | 0.511 | 0.521 | -0.09 | 0.055 | 0.258 | 0.28 | -0.174 | 0.081 | 1.015 | 1.015 |  |
| A1 | c1p0_g0p3 | published | 1 | all | 0.544 | 0.531 | -0.019 | 0.049 | 0.319 | 0.319 | -0.04 | 0.046 | 1.072 | 1.009 | None |
| A1 | c1p0_g0p3 | published | 1 | without_patient_16 | 0.535 | 0.521 | -0.02 | 0.052 | 0.28 | 0.28 | -0.042 | 0.048 | 1.054 | 1.015 |  |
| A1 | c3p0_g0p3 | published | 1 | all | 0.544 | 0.531 | -0.022 | 0.044 | 0.312 | 0.319 | -0.039 | 0.018 | 1.111 | 1.009 | None |
| A1 | c3p0_g0p3 | published | 1 | without_patient_16 | 0.535 | 0.521 | -0.023 | 0.047 | 0.273 | 0.28 | -0.043 | 0.02 | 1.092 | 1.015 |  |
| C1 | c0p3_gscale | published | 1 | all | 0.609 | 0.707 | -0.183 | -0.006 | 0.431 | 0.507 | -0.15 | 0.021 | 0.932 | 0.957 | None |
| C1 | c0p3_gscale | published | 1 | without_patient_16 | 0.628 | 0.716 | -0.173 | 0.004 | 0.455 | 0.508 | -0.127 | 0.038 | 0.912 | 0.951 |  |
| C1 | c3p0_gscale | published | 1 | all | 0.724 | 0.707 | -0.018 | 0.053 | 0.514 | 0.507 | -0.04 | 0.061 | 1.047 | 0.957 | None |
| C1 | c3p0_gscale | published | 1 | without_patient_16 | 0.73 | 0.716 | -0.02 | 0.051 | 0.508 | 0.508 | -0.046 | 0.057 | 1.041 | 0.951 |  |
| C1 | c1p0_g0p3 | published | 1 | all | 0.622 | 0.707 | -0.21 | 0.035 | 0.465 | 0.507 | -0.174 | 0.065 | 0.868 | 0.957 | None |
| C1 | c1p0_g0p3 | published | 1 | without_patient_16 | 0.645 | 0.716 | -0.194 | 0.049 | 0.5 | 0.508 | -0.119 | 0.076 | 0.874 | 0.951 |  |
| C1 | c3p0_g0p3 | published | 1 | all | 0.694 | 0.707 | -0.088 | 0.07 | 0.507 | 0.507 | -0.142 | 0.118 | 0.97 | 0.957 | None |
| C1 | c3p0_g0p3 | published | 1 | without_patient_16 | 0.72 | 0.716 | -0.059 | 0.084 | 0.545 | 0.508 | -0.065 | 0.136 | 0.977 | 0.951 |  |
| A1 | c0p3_gscale | published | 0.5 | all | 0.435 | 0.401 | 0 | 0.085 | 0.208 | 0.16 | -0.01 | 0.126 | 0.613 | 0.702 | None |
| A1 | c0p3_gscale | published | 0.5 | without_patient_16 | 0.429 | 0.401 | -0.003 | 0.079 | 0.174 | 0.136 | -0.023 | 0.117 | 0.604 | 0.668 |  |
| A1 | c3p0_gscale | published | 0.5 | all | 0.418 | 0.401 | -0.01 | 0.048 | 0.188 | 0.16 | -0.01 | 0.092 | 0.702 | 0.702 | None |
| A1 | c3p0_gscale | published | 0.5 | without_patient_16 | 0.415 | 0.401 | -0.013 | 0.045 | 0.159 | 0.136 | -0.016 | 0.09 | 0.707 | 0.668 |  |
| A1 | c1p0_g0p3 | published | 0.5 | all | 0.391 | 0.401 | -0.064 | 0.063 | 0.174 | 0.16 | -0.087 | 0.108 | 0.6 | 0.702 | None |
| A1 | c1p0_g0p3 | published | 0.5 | without_patient_16 | 0.39 | 0.401 | -0.065 | 0.06 | 0.152 | 0.136 | -0.1 | 0.111 | 0.565 | 0.668 |  |
| A1 | c3p0_g0p3 | published | 0.5 | all | 0.429 | 0.401 | -0.03 | 0.126 | 0.208 | 0.16 | -0.055 | 0.196 | 0.46 | 0.702 | None |
| A1 | c3p0_g0p3 | published | 0.5 | without_patient_16 | 0.429 | 0.401 | -0.031 | 0.13 | 0.189 | 0.136 | -0.069 | 0.205 | 0.45 | 0.668 |  |
| C1 | c0p3_gscale | published | 0.5 | all | 0.476 | 0.503 | -0.069 | 0.008 | 0.271 | 0.292 | -0.064 | 0 | 0.421 | 0.46 | None |
| C1 | c0p3_gscale | published | 0.5 | without_patient_16 | 0.496 | 0.525 | -0.069 | 0.009 | 0.295 | 0.318 | -0.069 | 0 | 0.424 | 0.463 |  |
| C1 | c3p0_gscale | published | 0.5 | all | 0.503 | 0.503 | -0.023 | 0.024 | 0.285 | 0.292 | -0.031 | 0.027 | 0.511 | 0.46 | None |
| C1 | c3p0_gscale | published | 0.5 | without_patient_16 | 0.525 | 0.525 | -0.025 | 0.025 | 0.311 | 0.318 | -0.032 | 0.029 | 0.514 | 0.463 |  |
| C1 | c1p0_g0p3 | published | 0.5 | all | 0.524 | 0.503 | -0.058 | 0.128 | 0.354 | 0.292 | -0.122 | 0.218 | 0.868 | 0.46 | None |
| C1 | c1p0_g0p3 | published | 0.5 | without_patient_16 | 0.546 | 0.525 | -0.062 | 0.13 | 0.386 | 0.318 | -0.145 | 0.225 | 0.874 | 0.463 |  |
| C1 | c3p0_g0p3 | published | 0.5 | all | 0.582 | 0.503 | 0.006 | 0.157 | 0.396 | 0.292 | 0 | 0.233 | 0.613 | 0.46 | None |
| C1 | c3p0_g0p3 | published | 0.5 | without_patient_16 | 0.606 | 0.525 | 0.005 | 0.162 | 0.432 | 0.318 | 0 | 0.248 | 0.617 | 0.463 |  |
