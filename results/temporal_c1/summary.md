# C1 with causal temporal features

**EXPLORATORY patient-cross-fitted evaluation, NOT strictly nested or fully leakage-free (selection-fold scores come from models that saw the held-out fold, and the threshold grid pools all folds).**

Primary rule (T-BD against committed C1, majority, 1 FA/h target, short seizures at matched FA/h): **met**.

```
{
 "model": "T-BD",
 "reference": "C1 committed (Phase 2)",
 "protocol": "majority",
 "fa_target": 1.0,
 "matched_fa_per_h": 0.9663597410885221,
 "d_sensitivity_short": 0.2516196786016299,
 "d_sensitivity_short_ci_low": 0.01459492602187919,
 "d_sensitivity_short_ci_high": 0.4597822652853034,
 "d_sensitivity": 0.14817183191566313,
 "d_sensitivity_ci_low": -0.015073934529962843,
 "d_sensitivity_ci_high": 0.32529343231243324,
 "realised_fa_per_h": 0.9845929437505698,
 "criteria": {
  "short_gain_at_least_min": true,
  "short_gain_ci_low_above_0": true,
  "realised_fa_per_h_within_limit": true,
  "overall_ci_low_at_least_min": true
 },
 "success": true,
 "stage": "EXPLORATORY patient-cross-fitted evaluation, NOT strictly nested or fully leakage-free (selection-fold scores come from models that saw the held-out fold, and the threshold grid pools all folds)"
}
```

Committed C1, reported separately:

| model | protocol | fa_target | sensitivity_arm | sensitivity_short_arm | fa_per_h_arm | latency_median_arm_s | seizure_patients_none_detected_arm |
|---|---|---|---|---|---|---|---|
| C1 committed (Phase 2) | majority | 1 | 0.474 | 0.194 | 0.966 | 44 | 6 |
| C1 committed (Phase 2) | majority | 0.5 | 0.402 | 0.147 | 0.52 | 46 | 10 |
| C1 committed (Phase 2) | published | 1 | 0.755 | 0.529 | 0.928 | 38 | 4 |
| C1 committed (Phase 2) | published | 0.5 | 0.591 | 0.363 | 0.609 | 30 | 7 |

T-B and T-D are descriptive ablations, and patient-exclusion analyses are post hoc.

| arm | role | protocol | fa_target | analysis | sensitivity_arm | sensitivity_ref | d_sensitivity_ci_low | sensitivity_short_arm | sensitivity_short_ref | d_sensitivity_short_ci_low | d_sensitivity_short_ci_high | fa_per_h_arm | fa_per_h_ref |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| T-BD | primary | majority | 1 | all_patients | 0.626 | 0.474 | -0.005 | 0.45 | 0.194 | 0 | 0.481 | 0.985 | 0.966 |
| T-B | descriptive ablation | majority | 1 | all_patients | 0.65 | 0.474 | 0.03 | 0.468 | 0.194 | 0.015 | 0.502 | 1.012 | 0.966 |
| T-D | descriptive ablation | majority | 1 | all_patients | 0.533 | 0.474 | 0.014 | 0.277 | 0.194 | 0.004 | 0.147 | 0.93 | 0.966 |
| T-BD | primary | majority | 1 | exclude_patient_eval_only | 0.604 | 0.551 | -0.022 | 0.341 | 0.254 | -0.022 | 0.244 | 0.981 | 0.963 |
| T-B | descriptive ablation | majority | 1 | exclude_patient_eval_only | 0.628 | 0.551 | 0.018 | 0.356 | 0.254 | -0.008 | 0.256 | 1.009 | 0.963 |
| T-D | descriptive ablation | majority | 1 | exclude_patient_eval_only | 0.585 | 0.551 | 0.005 | 0.293 | 0.254 | -0.008 | 0.096 | 0.879 | 0.963 |
| T-BD | primary | majority | 1 | exclude_top_short_burden_eval_only | 0.69 | 0.62 | -0.023 | 0.434 | 0.271 | 0 | 0.337 | 0.974 | 0.984 |
| T-B | descriptive ablation | majority | 1 | exclude_top_short_burden_eval_only | 0.712 | 0.62 | 0.027 | 0.426 | 0.271 | 0.008 | 0.331 | 0.974 | 0.984 |
| T-D | descriptive ablation | majority | 1 | exclude_top_short_burden_eval_only | 0.655 | 0.62 | 0.004 | 0.333 | 0.271 | -0.012 | 0.13 | 0.887 | 0.984 |
| T-BD | primary | majority | 1 | exclude_high_contamination_eval_only | 0.616 | 0.389 | 0.042 | 0.461 | 0.151 | 0.013 | 0.527 | 1.028 | 1.018 |
| T-B | descriptive ablation | majority | 1 | exclude_high_contamination_eval_only | 0.625 | 0.389 | 0.043 | 0.483 | 0.151 | 0.031 | 0.549 | 1.067 | 1.018 |
| T-D | descriptive ablation | majority | 1 | exclude_high_contamination_eval_only | 0.458 | 0.389 | 0.007 | 0.237 | 0.151 | -0.014 | 0.152 | 0.979 | 1.018 |
| T-BD | primary | majority | 0.5 | all_patients | 0.457 | 0.402 | -0.087 | 0.263 | 0.147 | -0.071 | 0.269 | 0.511 | 0.52 |
| T-B | descriptive ablation | majority | 0.5 | all_patients | 0.535 | 0.402 | 0.007 | 0.324 | 0.147 | -0.027 | 0.349 | 0.438 | 0.52 |
| T-D | descriptive ablation | majority | 0.5 | all_patients | 0.376 | 0.402 | -0.075 | 0.126 | 0.147 | -0.08 | 0.019 | 0.465 | 0.52 |
| T-BD | primary | majority | 0.5 | exclude_patient_eval_only | 0.473 | 0.473 | -0.11 | 0.224 | 0.2 | -0.091 | 0.187 | 0.491 | 0.518 |
| T-B | descriptive ablation | majority | 0.5 | exclude_patient_eval_only | 0.537 | 0.473 | -0.007 | 0.254 | 0.2 | -0.045 | 0.189 | 0.426 | 0.518 |
| T-D | descriptive ablation | majority | 0.5 | exclude_patient_eval_only | 0.434 | 0.473 | -0.083 | 0.156 | 0.2 | -0.094 | 0.005 | 0.472 | 0.518 |
| T-BD | primary | majority | 0.5 | exclude_top_short_burden_eval_only | 0.557 | 0.525 | -0.113 | 0.326 | 0.209 | -0.03 | 0.288 | 0.497 | 0.526 |
| T-B | descriptive ablation | majority | 0.5 | exclude_top_short_burden_eval_only | 0.617 | 0.525 | 0.022 | 0.31 | 0.209 | -0.031 | 0.259 | 0.429 | 0.526 |
| T-D | descriptive ablation | majority | 0.5 | exclude_top_short_burden_eval_only | 0.497 | 0.525 | -0.083 | 0.202 | 0.209 | -0.036 | 0.018 | 0.477 | 0.526 |
| T-BD | primary | majority | 0.5 | exclude_high_contamination_eval_only | 0.466 | 0.323 | 0.011 | 0.276 | 0.112 | -0.037 | 0.301 | 0.548 | 0.558 |
| T-B | descriptive ablation | majority | 0.5 | exclude_high_contamination_eval_only | 0.504 | 0.323 | 0.018 | 0.332 | 0.112 | -0.015 | 0.382 | 0.45 | 0.558 |
| T-D | descriptive ablation | majority | 0.5 | exclude_high_contamination_eval_only | 0.332 | 0.323 | -0.017 | 0.112 | 0.112 | -0.044 | 0.025 | 0.499 | 0.558 |
| T-BD | primary | published | 1 | all_patients | 0.748 | 0.755 | -0.077 | 0.548 | 0.529 | -0.11 | 0.206 | 0.938 | 0.928 |
| T-B | descriptive ablation | published | 1 | all_patients | 0.794 | 0.755 | -0.012 | 0.605 | 0.529 | -0.028 | 0.257 | 0.948 | 0.928 |
| T-D | descriptive ablation | published | 1 | all_patients | 0.718 | 0.755 | -0.084 | 0.497 | 0.529 | -0.12 | 0.059 | 0.918 | 0.928 |
| T-BD | primary | published | 1 | exclude_patient_eval_only | 0.752 | 0.78 | -0.087 | 0.538 | 0.566 | -0.132 | 0.105 | 0.943 | 0.923 |
| T-B | descriptive ablation | published | 1 | exclude_patient_eval_only | 0.796 | 0.78 | -0.022 | 0.593 | 0.566 | -0.044 | 0.153 | 0.953 | 0.923 |
| T-D | descriptive ablation | published | 1 | exclude_patient_eval_only | 0.736 | 0.78 | -0.09 | 0.517 | 0.566 | -0.137 | 0.032 | 0.913 | 0.923 |
| T-BD | primary | published | 1 | exclude_top_short_burden_eval_only | 0.871 | 0.837 | 0.005 | 0.661 | 0.581 | 0 | 0.194 | 0.96 | 0.97 |
| T-B | descriptive ablation | published | 1 | exclude_top_short_burden_eval_only | 0.876 | 0.837 | -0.007 | 0.694 | 0.581 | -0.013 | 0.294 | 0.96 | 0.97 |
| T-D | descriptive ablation | published | 1 | exclude_top_short_burden_eval_only | 0.831 | 0.837 | -0.019 | 0.581 | 0.581 | 0 | 0 | 0.96 | 0.97 |
| T-BD | primary | published | 1 | exclude_high_contamination_eval_only | 0.735 | 0.661 | 0.012 | 0.52 | 0.39 | 0.017 | 0.278 | 0.978 | 0.989 |
| T-B | descriptive ablation | published | 1 | exclude_high_contamination_eval_only | 0.741 | 0.661 | 0 | 0.54 | 0.39 | 0.01 | 0.348 | 0.978 | 0.989 |
| T-D | descriptive ablation | published | 1 | exclude_high_contamination_eval_only | 0.672 | 0.661 | -0.013 | 0.42 | 0.39 | 0 | 0.067 | 0.978 | 0.989 |
| T-BD | primary | published | 0.5 | all_patients | 0.642 | 0.591 | -0.007 | 0.459 | 0.363 | 0.025 | 0.213 | 0.509 | 0.609 |
| T-B | descriptive ablation | published | 0.5 | all_patients | 0.691 | 0.591 | 0.03 | 0.446 | 0.363 | 0.017 | 0.167 | 0.459 | 0.609 |
| T-D | descriptive ablation | published | 0.5 | all_patients | 0.609 | 0.591 | -0.014 | 0.357 | 0.363 | -0.071 | 0.046 | 0.499 | 0.609 |
| T-BD | primary | published | 0.5 | exclude_patient_eval_only | 0.648 | 0.607 | -0.016 | 0.455 | 0.379 | 0.017 | 0.183 | 0.512 | 0.612 |
| T-B | descriptive ablation | published | 0.5 | exclude_patient_eval_only | 0.701 | 0.607 | 0.021 | 0.448 | 0.379 | 0.006 | 0.149 | 0.462 | 0.612 |
| T-D | descriptive ablation | published | 0.5 | exclude_patient_eval_only | 0.632 | 0.607 | -0.007 | 0.386 | 0.379 | -0.058 | 0.057 | 0.502 | 0.612 |
| T-BD | primary | published | 0.5 | exclude_top_short_burden_eval_only | 0.843 | 0.736 | 0.043 | 0.613 | 0.435 | 0.068 | 0.313 | 0.517 | 0.633 |
| T-B | descriptive ablation | published | 0.5 | exclude_top_short_burden_eval_only | 0.826 | 0.736 | 0.032 | 0.565 | 0.435 | 0.032 | 0.25 | 0.464 | 0.633 |
| T-D | descriptive ablation | published | 0.5 | exclude_top_short_burden_eval_only | 0.775 | 0.736 | 0.013 | 0.468 | 0.435 | 0 | 0.064 | 0.517 | 0.633 |
| T-BD | primary | published | 0.5 | exclude_high_contamination_eval_only | 0.688 | 0.571 | 0.049 | 0.45 | 0.31 | 0.053 | 0.265 | 0.531 | 0.648 |
| T-B | descriptive ablation | published | 0.5 | exclude_high_contamination_eval_only | 0.651 | 0.571 | 0.006 | 0.39 | 0.31 | -0.013 | 0.2 | 0.478 | 0.648 |
| T-D | descriptive ablation | published | 0.5 | exclude_high_contamination_eval_only | 0.587 | 0.571 | -0.039 | 0.29 | 0.31 | -0.104 | 0.054 | 0.531 | 0.648 |
| T-BD | primary | majority | 1 | exclude_patient_from_selection | 0.613 | 0.549 | -0.008 | 0.356 | 0.254 | 0.005 | 0.251 | 1 | 0.935 |
| T-B | descriptive ablation | majority | 1 | exclude_patient_from_selection | 0.64 | 0.549 | 0.04 | 0.38 | 0.254 | 0.025 | 0.273 | 0.916 | 0.935 |
| T-D | descriptive ablation | majority | 1 | exclude_patient_from_selection | 0.568 | 0.549 | 0 | 0.278 | 0.254 | -0.005 | 0.06 | 0.99 | 0.935 |
| T-BD | primary | majority | 0.5 | exclude_patient_from_selection | 0.482 | 0.487 | -0.128 | 0.229 | 0.21 | -0.104 | 0.189 | 0.546 | 0.518 |
| T-B | descriptive ablation | majority | 0.5 | exclude_patient_from_selection | 0.492 | 0.487 | -0.09 | 0.224 | 0.21 | -0.107 | 0.189 | 0.537 | 0.518 |
| T-D | descriptive ablation | majority | 0.5 | exclude_patient_from_selection | 0.442 | 0.487 | -0.114 | 0.156 | 0.21 | -0.114 | 0.01 | 0.472 | 0.518 |
