# Short-seizure fusion of A1 and C1

**Stage 1: patient-cross-fitted and exploratory, NOT strictly nested (selection-fold scores come from models that saw the held-out fold).**

Pre-specified primary rule (F2 vs C1, majority, postprocessed, <= 1 FA/h): **not met**.

F1 is secondary and F3 exploratory: neither can replace F2. Patient-exclusion analyses are post hoc. The hypothesis came from held-out A1/C1 discordance, so only an independent dataset would be confirmatory.

| arm | reference | role | analysis | protocol | fa_target | sensitivity_arm | sensitivity_ref | d_sensitivity_ci_low | sensitivity_short_arm | sensitivity_short_ref | d_sensitivity_short_ci_low | d_sensitivity_short_ci_high | d_sensitivity_short_ci98_low | d_sensitivity_short_ci98_high | fa_per_h_arm | primary | success |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| F2 | C1 | primary | all_patients | majority | 1 | 0.465 | 0.474 | -0.097 | 0.263 | 0.194 | -0.049 | 0.16 | -0.063 | 0.176 | 1.039 | True | False |
| F2 | A1 | primary | all_patients | majority | 1 | 0.465 | 0.398 | -0.004 | 0.263 | 0.227 | -0.045 | 0.154 | -0.054 | 0.192 | 1.039 | False | None |
| F1 | C1 | secondary | all_patients | majority | 1 | 0.514 | 0.474 | -0.02 | 0.277 | 0.194 | 0 | 0.149 | -0.014 | 0.164 | 0.93 | False | None |
| F1 | A1 | secondary | all_patients | majority | 1 | 0.514 | 0.398 | 0.014 | 0.277 | 0.227 | -0.056 | 0.202 | -0.072 | 0.235 | 0.93 | False | None |
| F3 | C1 | exploratory | all_patients | majority | 1 | 0.484 | 0.474 | -0.014 | 0.223 | 0.194 | -0.006 | 0.057 | -0.011 | 0.061 | 1.039 | False | None |
| F3 | A1 | exploratory | all_patients | majority | 1 | 0.484 | 0.398 | -0.042 | 0.223 | 0.227 | -0.138 | 0.177 | -0.16 | 0.217 | 1.039 | False | None |
| F2 | C1 | primary | all_patients | majority | 0.5 | 0.352 | 0.402 | -0.111 | 0.133 | 0.147 | -0.088 | 0.043 | -0.107 | 0.053 | 0.492 | False | None |
| F2 | A1 | primary | all_patients | majority | 0.5 | 0.352 | 0.262 | 0.036 | 0.133 | 0.09 | -0.006 | 0.119 | -0.015 | 0.139 | 0.492 | False | None |
| F1 | C1 | secondary | all_patients | majority | 0.5 | 0.352 | 0.402 | -0.092 | 0.104 | 0.147 | -0.117 | 0.014 | -0.133 | 0.025 | 0.556 | False | None |
| F1 | A1 | secondary | all_patients | majority | 0.5 | 0.352 | 0.262 | 0.027 | 0.104 | 0.09 | -0.035 | 0.097 | -0.041 | 0.12 | 0.556 | False | None |
| F3 | C1 | exploratory | all_patients | majority | 0.5 | 0.366 | 0.402 | -0.073 | 0.129 | 0.147 | -0.045 | 0.004 | -0.053 | 0.008 | 0.574 | False | None |
| F3 | A1 | exploratory | all_patients | majority | 0.5 | 0.366 | 0.262 | 0.033 | 0.129 | 0.09 | -0.034 | 0.144 | -0.044 | 0.169 | 0.574 | False | None |
| F2 | C1 | primary | all_patients | published | 1 | 0.688 | 0.755 | -0.125 | 0.478 | 0.529 | -0.139 | 0.068 | -0.157 | 0.107 | 0.998 | False | None |
| F2 | A1 | primary | all_patients | published | 1 | 0.688 | 0.573 | -0.047 | 0.478 | 0.35 | -0.113 | 0.33 | -0.14 | 0.374 | 0.998 | False | None |
| F1 | C1 | secondary | all_patients | published | 1 | 0.761 | 0.755 | -0.039 | 0.586 | 0.529 | -0.034 | 0.196 | -0.047 | 0.246 | 0.839 | False | None |
| F1 | A1 | secondary | all_patients | published | 1 | 0.761 | 0.573 | 0.035 | 0.586 | 0.35 | -0.009 | 0.431 | -0.05 | 0.464 | 0.839 | False | None |
| F3 | C1 | exploratory | all_patients | published | 1 | 0.715 | 0.755 | -0.081 | 0.484 | 0.529 | -0.122 | 0.059 | -0.135 | 0.083 | 1.028 | False | None |
| F3 | A1 | exploratory | all_patients | published | 1 | 0.715 | 0.573 | -0.017 | 0.484 | 0.35 | -0.113 | 0.339 | -0.15 | 0.375 | 1.028 | False | None |
| F2 | C1 | primary | all_patients | published | 0.5 | 0.503 | 0.591 | -0.133 | 0.274 | 0.363 | -0.135 | -0.036 | -0.146 | -0.022 | 0.499 | False | None |
| F2 | A1 | primary | all_patients | published | 0.5 | 0.503 | 0.403 | 0.013 | 0.274 | 0.153 | -0.043 | 0.251 | -0.067 | 0.279 | 0.499 | False | None |
| F1 | C1 | secondary | all_patients | published | 0.5 | 0.588 | 0.591 | -0.042 | 0.338 | 0.363 | -0.065 | 0.024 | -0.075 | 0.036 | 0.489 | False | None |
| F1 | A1 | secondary | all_patients | published | 0.5 | 0.588 | 0.403 | 0.065 | 0.338 | 0.153 | -0.009 | 0.328 | -0.061 | 0.363 | 0.489 | False | None |
| F3 | C1 | exploratory | all_patients | published | 0.5 | 0.585 | 0.591 | -0.011 | 0.357 | 0.363 | -0.014 | 0 | -0.016 | 0 | 0.639 | False | None |
| F3 | A1 | exploratory | all_patients | published | 0.5 | 0.585 | 0.403 | 0.074 | 0.357 | 0.153 | 0.02 | 0.348 | -0.02 | 0.375 | 0.639 | False | None |
