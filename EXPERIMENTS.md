# Neonatal Seizure Detection: Experiment Record

Covers experiments E0–E15 (Demo 2), E18, E19, E23, E24, the light-smoothing experiment and the T-BD-S3 profile on the Helsinki neonatal EEG dataset (79 recordings). Last updated 2026-12-02.

Experiment numbers are kept from the full research record. E16, E17, E20, E21, E22 and E25–E28 were exploratory analyses that did not change the frozen models; they are not part of this repository, and nothing here depends on them.

**Final evaluation of the frozen models (T-BD primary; T-B and LGBM-TB exploratory) and the T-BD-S3 operating profile used by the monitoring station: see [`FINAL_EVALUATION.md`](FINAL_EVALUATION.md).**

Numbers come from saved files in this repository unless a line says otherwise. Sensitivities are percentages of expert-marked seizure events. Confidence intervals (CIs) are 95% paired patient-bootstrap intervals with 2,000 resamples, in percentage points when they describe a difference. "Unavailable" means the metric was never computed or saved.

## Executive summary

**Original detector.** The baseline, **A0**, is an RBF SVC on 174 window-level features, followed by causal postprocessing. At a 1 FA/h target it reached window AUROC 0.798 and AUPRC 0.530. It detected 33.5% of majority-protocol seizures at 1.003 FA/h, and 16.5% of seizures shorter than 60 s.

**Two pre-specified experiments met their success criteria.**
- **C1 vs A0 (E9).** Per-channel spike features raised majority sensitivity from 33.5% to 47.4% (+13.8 points, CI +1.1 to +26.5), with FA/h 1.003 and 0.966. Short-seizure sensitivity did not significantly improve. The comparison is uncorrected across three arms, and fold 3 supplies +54 of the net +68 detections.
- **T-BD vs C1 (E14).** Causal temporal features raised short-seizure sensitivity by +25.2 points at matched FA/h 0.966 (CI +1.5 to +46.0), and all four rules were met. **This is not a universally established improvement:** patient 16 supplies 71% of the net gain, 89% of the net gain is in seizures only 2 of 3 experts marked, and sensitivity under the published consensus protocol did not improve at 1 FA/h.

**Approaches that did not meaningfully improve results:** the ConvLSTM/SVC/RF ensemble (E6), dual-threshold detection (E8), C/gamma tuning (E10), A1 + C1 fusion (E11), and short-seizure postprocessing rules (E12).

**E18, E19, E23 (2026-11-29): no supported improvement.** T-B vs T-BD (E18), LightGBM on T-B features (E19) and a timing-tuned postprocessing baseline (E23) each failed their frozen criteria. Among T-BD, T-B and LGBM-TB, none demonstrated a statistically supported improvement over the others under the tested conditions. **T-BD remains the primary model** because of its pre-specified improvement over the baseline (E14). Separately from sensitivity, re-tuning postprocessing for timeliness raised short-seizure timely sensitivity at the cost of standard sensitivity (section 3, "Timeliness").

**Light smoothing and T-BD-S3 (post hoc, 2026-12).** Restricting T-BD's smoothing to 3 windows (T-BD-S3; same classifier and predictions) met all seven frozen criteria: timely short-seizure sensitivity +9.0 points at matched 1 FA/h (CI +4.2 to +15.5) with overall sensitivity +1.2 (CI −1.6 to +5.5). It is internal support only, not independent confirmation. T-BD-S3 at the majority 1 FA/h point drives the monitoring station; T-BD stays the frozen primary model of the final evaluation.

**Model freeze and published benchmark (E24, 2026-11-29).** Models are frozen with T-BD as the primary model; T-B and LGBM-TB are exploratory alternatives (LGBM-TB: 82.1% published-reference event sensitivity at 1.018 FD/h, median per-patient AUC 0.971 without centred smoothing; no statistical superiority shown). The often-cited ~86.6% published event sensitivity at 1 FD/h is unverified. Published code uses future data (epoch alignment, centred smoothing), a 23 s collar and a pooled kappa-optimal threshold; E24 documents these differences descriptively.

**Biggest remaining scientific limitations.**
- One dataset, with no external validation.
- Thresholds are cross-fitted rather than strictly nested, for every event-level result since E3.
- Results are concentrated in a few patients and folds.
- Expert disagreement decides which seizures are counted, and no adjudication has been done.
- Several pre-specified comparisons are not corrected for multiplicity.

**Most relevant for the final demo and report:** E9 (C1), E14 (T-BD, with its caveats), E7 (why the reference standard matters), E3 (event-level framing) and E15 (consensus evaluation). E8 and E12 are useful as honest negative results.

**No CNN or ConvNeXt experiment exists in this project.** The deep model evaluated here is a ConvLSTM (E2). A `tsai` `LSTMPlus` model appears only in the historical `zolboo/` scripts on `origin/main` (E1).

## Contents

1. [Experiment overview](#1-experiment-overview)
2. [Detailed experiment documentation](#2-detailed-experiment-documentation)
3. [Improvement tracker](#3-improvement-tracker)
4. [Unsuccessful experiments](#4-unsuccessful-experiments)
5. [File ownership map](#5-file-ownership-map)
6. [Evaluation caveats](#6-evaluation-caveats)
7. [Consensus evaluation (E15)](#7-consensus-evaluation-e15)
8. [Known gaps and inconsistencies](#8-known-gaps-and-inconsistencies)

## Conditions shared by most experiments

These apply from E2 onward unless an experiment says otherwise.

| Item | Definition |
|---|---|
| Patient split | 5 folds by patient, `results/folds.csv`; no patient in both training and test |
| Window metrics | AUROC and AUPRC per fold, mean of 5 folds, 60,885 windows (8,501 positive), excluding ambiguous and ineligible windows |
| Majority protocol | A second is seizure if at least 2 of 3 experts mark it. 492 events, 278 short (under 60 s), 46 patients, 109.7 hours |
| Published protocol | All 3 experts, runs of at least 10 s. 330 events, 157 short, 39 patients, 100.2 hours. False alarms must overlap no expert-marked second |
| Threshold selection | Postprocessing and threshold for fold f are chosen on the other 4 folds, for a stated FA/h target |
| Nesting | Cross-fitted, **not strictly nested**: selection-fold scores come from models trained on fold f's patients, and the threshold grid pools all folds |

FA/h targets (1.0 or 0.5) are selection targets, not guarantees. Realized FA/h is always the number to read.

## 1. Experiment overview

| ID | Name | Question | What changed | Baseline | Key results | Improved? | Status |
|---|---|---|---|---|---|---|---|
| E0 | Data pipeline | Can the data be windowed, labelled and featurized? | Preprocessing, QC, labels, features | None | 67,025 windows; 60,885 in the training mask | Not applicable | Active |
| E1 | neoSeer reproduction, SPH/SOP forecasting | Are forecasting claims sound? | Reproduction and extension | neoSeer's 0.80 | From notes: 0.80 reproduced, random 0.72 | No | Completed (historical) |
| E2 | Window-level baselines | Which model separates windows best? | LogReg, RF, KNN, SVC, ConvLSTM; sets 1, 2 | Each other | Set 2 AUROC: ConvLSTM 0.813, SVC 0.798 | No test made | Completed |
| E3 | Event-level baseline, postprocessing | How good is detection at event level? | Smoothing, duration and merge grid | No postprocessing | SVC 25.6% at 0.675 FA/h, to 33.5% at 1.003 | Not like-for-like | Completed |
| E4 | Error analysis | Why are seizures missed? | Descriptive analysis | None | Separability is the main limit | Not applicable | Completed |
| E5 | Label analysis | Are short seizures poorly labelled? | Descriptive analysis | None | 276 of 278 short events have positive training windows | Not applicable | Completed |
| E6 | Three-model ensemble | Does combining models help? | Calibrated, rank, vote2 | SVC + postprocessing | 32.1% vs 33.5%, both 1.003 FA/h | No | Unsuccessful |
| E7 | Phase 1 protocols and analyses | How does the reference change results? | Majority, unanimous, published | None | SVC 33.5%, 38.2%, 47.3% (different references) | Not applicable | Completed |
| E8 | Dual-threshold | Can a raw alarm path recover short seizures? | Second, unsmoothed alarm path | SVC Phase 1 | Short 16.5% to 16.5%, CI [0, 0] | No | Unsuccessful |
| E9 | Phase 2 features | Do spike and per-channel features help? | Arms A1, S, C0, C1 | A0 | C1 47.4% vs 33.5%, +13.8 (CI +1.1 to +26.5) | **Yes (C1 only)** | Completed |
| E10 | C/gamma pilot | Does tuning help A1 and C1? | 8 configurations | Arm defaults | 0 of 8 passed the gate | No | Unsuccessful |
| E11 | A1 + C1 fusion | Does fusion help short seizures? | F2, F1, F3 | C1 | F2 short CI −4.9 to +16.0 | No | Unsuccessful |
| E12 | Short-seizure postprocessing | Do persistence rules help? | 12 frozen rules | R0-clean | C1 short 21.9% vs 20.1%, gain under 3 points | No | Unsuccessful |
| E13 | Preliminary T-BD | Is T-BD promising quickly? | T-BD only | Committed C1 | Identical to E14's T-BD | Same as E14 | Superseded |
| E14 | Temporal features | Do causal temporal features help? | T-BD (primary), T-B, T-D | Committed C1 | Short +25.2 at matched FA (CI +1.5 to +46.0) | **Yes on the rule; heavily qualified** | Completed |
| E15 | Consensus evaluation | How do C1 and A0 score under all-3 references? | Re-scoring R330, R343 | A0 | R330 unchanged thresholds: C1 68.2% vs A0 43.3%, +24.8 (CI +10.9 to +36.0) | Not applicable (no criterion; C1 ahead under every reference) | Completed (post hoc) |
| E18 | T-B vs T-BD | Is T-B better than T-BD? | Existing predictions, frozen criteria | T-BD | +2.1 (CI −2.5 to +8.2); 83% from patient 41 | No | Completed |
| E19 | LGBM-TB | Does LightGBM beat the SVC on T-B features? | Per-channel LightGBM, fixed hyperparameters | SVC T-B | +1.0 (CI −8.5 to +8.4) | No | Completed |
| E23 | Fair timing baseline | Does two-threshold beat a timing-tuned single threshold? | Same grid and rule for all methods | Timing-tuned single threshold | Timely −0.7 (CI −2.3 to +0.1) | No | Completed |
| E24 | Published-benchmark note | Why do published Helsinki SVM results look higher? | Descriptive, no new model | Our primary evaluation | Gap in median patient AUC disappears for LGBM-TB under centred smoothing; event benchmark unverified | Not applicable | Descriptive note |
| LS | Light smoothing | Does smoothing over fewer windows give more timely alarms without losing sensitivity? | T-BD and T-B selections restricted to smoothing 1 (S1) or 3 (S3) | Each model's saved selection | T-BD-S3 matched 1 FA/h: timely short +9.0 (CI +4.2 to +15.5), overall +1.2 (CI −1.6 to +5.5) | **Yes for T-BD-S3 (post hoc, internal support)** | Completed |
| S3 | T-BD-S3 profile | Full operating profile of T-BD-S3 | No new model; window, event, timing and causality checks | T-BD, T-B, LGBM-TB | 38 of 38 verification checks passed; see `FINAL_EVALUATION.md` | Not applicable | Completed |

## 2. Detailed experiment documentation

Exact file paths are in [section 5](#5-file-ownership-map).

### E0. Data pipeline

- **Purpose:** turn raw EEG into consistently labelled windows and features.
- **Methods:** preprocessing, QC, 12 s windows with a 6 s stride, 2-of-3 expert labels, and features (`METHODOLOGY.md` sections 2–9, 12).
- **Files:** `helsinki/`, `scripts/build_feature_table.py`, `scripts/build_phase2_features.py`, `scripts/check_setup.py`; output in the external `data/processed/` folder (sibling of this repository).
- **Dependencies:** every later experiment uses it.
- **Evaluation:** window and label counts only.
- **Results:** 67,025 windows; labels 8,516 positive, 53,789 negative, 4,720 ambiguous; 65,504 eligible; training mask 60,885 (8,501 positive). AUROC, AUPRC and event metrics are not applicable.
- **Success criteria:** none.
- **Limitations:** QC thresholds were calibrated on two recordings (`METHODOLOGY.md` section 19).

### E1. neoSeer reproduction and SPH/SOP forecasting

- **Purpose:** test whether seizure forecasting claims hold up.
- **Methods:** reproduced neoSeer's alarm-based evaluation and extended it to Helsinki.
- **Files:** only `zolboo/` on `origin/main` remains; the extension code was deleted.
- **Dependencies:** none.
- **Evaluation:** alarm-based AUROC; detection metrics unavailable.
- **Results (from project notes, not verifiable from this repository):** neoSeer's SPH3/SOP7 AUROC 0.80 was reproduced, random scores reached 0.72 on the same metric, and Helsinki causal 3–10 minute models were about 0.5.
- **Success criteria:** none.
- **Conclusion:** the headline AUROC is strongly affected by the metric and cohort pooling.

### E2. Window-level baselines

- **Purpose:** compare standard models on window classification. Exploratory; no formal hypothesis.
- **Methods:** LogReg, RF, KNN, SVC and ConvLSTM on 165-column (set 1) and 174-column (set 2) features, with settings fixed in advance. SVC trains on all positives plus 20,000 negatives.
- **Dependencies:** SVC set 2 becomes A0 in E3–E9.
- **Evaluation:** window-level only. Results are mean ± SD across folds.

| Model | AUROC set 1 | AUROC set 2 | AUPRC set 1 | AUPRC set 2 |
|---|---|---|---|---|
| LogReg | 0.754 ± 0.065 | 0.761 ± 0.066 | 0.419 ± 0.148 | 0.430 ± 0.153 |
| RF | 0.782 ± 0.053 | 0.792 ± 0.055 | 0.492 ± 0.100 | 0.511 ± 0.090 |
| KNN | 0.754 ± 0.038 | 0.760 ± 0.038 | 0.444 ± 0.077 | 0.457 ± 0.069 |
| SVC | 0.792 ± 0.038 | 0.798 ± 0.041 | 0.523 ± 0.087 | 0.530 ± 0.086 |
| ConvLSTM | 0.805 ± 0.063 | 0.813 ± 0.059 | 0.569 ± 0.105 | 0.585 ± 0.096 |

- **Success criteria:** none.
- **Limitations and conclusion:** fold-to-fold SD exceeds most model differences, and no significance test was run. ConvLSTM's window-level lead did not carry over to events (E3).

### E3. Event-level baseline and postprocessing

- **Purpose:** measure real detection, not window scoring, and test causal postprocessing.
- **Methods:** causal smoothing (1, 3, 5, 7 windows), minimum duration (0, 12, 18, 24 s) and merge gap (0, 6, 12, 30 s).
- **Dependencies:** E2 predictions. E4, E6, E7 and every later event-level experiment reuse its matching code.
- **Evaluation:** majority protocol, thresholds from the other 4 folds.

| Model | No postprocessing (1 FA/h target) | Postprocessed (1 FA/h target) | Short, postprocessed | Postprocessed (0.5 FA/h target) |
|---|---|---|---|---|
| SVC | 25.6% at 0.675 FA/h | 33.5% at 1.003 | 16.5% (46 of 278) | 26.0% at 0.520 |
| ConvLSTM | 19.3% at 0.219 | 30.9% at 0.985 | 10.8% (30) | 27.8% at 0.529 |
| RF | 20.1% at 0.784 | 26.6% at 1.222 | 9.4% (26) | 22.0% at 0.711 |

- **Success criteria:** none.
- **Limitations and conclusion:** sensitivity rose together with FA/h, and no paired test was run, so this is not a like-for-like improvement. Without postprocessing the SVC used only 0.675 FA/h of its 1 FA/h budget.

### E4. Error analysis

- **Purpose:** describe why events are missed. Evaluation-only, exploratory.
- **Methods:** classifies each miss by peak score against background percentiles.
- **Dependencies:** E3. Its code is imported by E6, E8, E11, E12.
- **Results:** for ConvLSTM postprocessed, 56.2% of misses have a peak score below the background 90th percentile.
- **Success criteria:** none.
- **Conclusion:** score separability, not only postprocessing, limits detection. AUROC and AUPRC are not applicable.

### E5. Label analysis

- **Purpose:** test whether short seizures are under-represented in training labels. Evaluation-only, exploratory.
- **Methods:** label coverage by seizure duration, and alternative label rules computed from annotations.
- **Dependencies:** E3 predictions; nothing imports it.
- **Results:** 276 of 278 short events have at least one positive training window (2 events under 12 s have none).
- **Success criteria:** none.
- **Conclusion:** missing labels are not the main reason short seizures are missed.

### E6. Three-model ensemble

- **Hypothesis:** combining ConvLSTM, SVC and RF improves event detection.
- **Methods:** Platt-calibrated mean, rank mean and median-rank vote, chosen on other folds with normalisation that never sees the held-out fold.
- **Dependencies:** E2, E3, E4. Its code is imported by E11.
- **Evaluation:** majority protocol, on a finer threshold grid.

| Method (1 FA/h target) | Sensitivity | Short | FA/h |
|---|---|---|---|
| SVC + postprocessing, earlier grid | 33.5% | 16.5% | 1.003 |
| SVC + postprocessing, ensemble grid | 33.9% | 16.5% | 1.076 |
| Ensemble best + postprocessing | 32.1% | 14.4% | 1.003 |
| Ensemble calibrated + postprocessing | 33.7% | 15.1% | 1.021 |

- **Results not computed:** AUROC and AUPRC, and any paired CI.
- **Conclusion:** no improvement. At the ensemble's own FA/h, the SVC curve reaches 35.8% (`results/events/ensemble/matched.csv`).

### E7. Phase 1 protocols, FROC, short seizures, patients, latency

- **Purpose:** measure how the reference standard changes results, and profile errors. Evaluation-only.
- **Methods:** re-scored saved predictions under majority, unanimous and published protocols.
- **Dependencies:** E2, E3. Used by E8–E15.
- **Evaluation:** own thresholds per protocol.

| Model (postprocessed, 1 FA/h target) | Majority | Unanimous | Published |
|---|---|---|---|
| SVC | 33.5% at 1.003 FA/h | 38.2% at 1.012 | 47.3% at 1.048 |
| ConvLSTM | 30.9% at 0.985 | 34.4% at 0.775 | 40.0% at 0.878 |
| RF | 26.6% at 1.222 | 30.9% at 1.067 | 35.2% at 1.018 |

**These columns must not be read as improvements: each uses a different event set.** SVC CIs are 24–46, 25–56 and 33–65.

- **Results:** short-seizure sensitivity for SVC is 16.5% majority (46 of 278) and 28.7% published (45 of 157). 17 of 46 majority seizure patients have no detected event.
- **Success criteria:** none.
- **Limitations:** the results are dominated by a few patients; patient 16 has 73 majority events.

### E8. Dual-threshold postprocessing

- **Hypothesis:** an unsmoothed alarm path can recover short seizures lost to smoothing without extra false alarms.
- **Status of test: pre-specified.** SVC, majority, 1 FA/h: the short-seizure CI must exclude 0, and the lower bound of the overall change must be at least −2 points.
- **Methods:** the union of the Phase 1 path and a raw path with thresholds chosen on other folds.
- **Dependencies:** E7. Its code is imported by E9 and later experiments.

| Metric | Reference | Dual | Difference |
|---|---|---|---|
| Short sensitivity | 16.5% | 16.5% | 0 [0, 0] |
| Overall sensitivity | 33.5% | 33.5% | 0 [0, 0] |
| FA/h | 1.003 | 1.003 | 0 |

- **Success criteria:** **not met.** Across 12 settings, detections changed by at most one event.
- **Conclusion:** the Phase 1 threshold already uses the false-alarm budget. Raw thresholds that fit the budget are above the short-seizure peaks, so the limit is separability.

### E9. Phase 2 spike and per-channel features

- **Hypothesis:** SNLEO and spike-correlation features and per-channel training improve event-level detection over A0.
- **Status of test: pre-specified** for A1, C0 and C1 vs A0 (majority, 1 FA/h): gain of at least 5 points, 95% CI above 0, realized FA/h at most 1.10. The three comparisons are **not corrected for multiplicity**. S vs A0, C1 vs A1 and C1 vs C0 are descriptive.
- **Methods:** RBF SVC throughout, untuned. A1 adds aggregated spike features (204 columns), S is spike-only (30), C0 is per-channel set 2 (58), C1 is per-channel set 2 plus spike (68). A window's channel score is the maximum over valid channels.
- **Dependencies:** E2, E3, E7, E8 code. Used by E10–E15.

| Arm | AUROC | AUPRC | Sensitivity | Short | FA/h |
|---|---|---|---|---|---|
| A0 | 0.798 ± 0.041 | 0.530 ± 0.086 | 33.5% (165 of 492) | 16.5% (46 of 278) | 1.003 |
| S | 0.802 ± 0.044 | 0.514 ± 0.145 | 33.5% | 11.9% | 1.094 |
| A1 | 0.853 ± 0.027 | 0.632 ± 0.064 | 39.8% | 22.7% | 1.021 |
| C0 | 0.816 ± 0.054 | 0.549 ± 0.134 | 35.0% | 13.3% | 0.893 |
| C1 | 0.886 ± 0.023 | 0.686 ± 0.103 | 47.4% (233) | 19.4% (54) | 0.966 |

| Comparison | Role | Change in sensitivity, CI | Change in short, CI | Met? |
|---|---|---|---|---|
| A1 vs A0 | Pre-specified | +6.3 (−0.0 to +11.5) | +6.1 (−3.2 to +12.9) | No |
| C0 vs A0 | Pre-specified | +1.4 (−6.9 to +11.1) | −3.2 (−14.0 to +11.2) | No |
| **C1 vs A0** | Pre-specified | **+13.8 (+1.1 to +26.5)** | +2.9 (−8.5 to +18.6) | **Yes** |
| C1 vs C0 | Descriptive | +12.4 (+5.2 to +22.1) | +6.1 (+3.4 to +11.4) | n/a |
| C1 vs A1 | Descriptive | +7.5 (−7.1 to +21.1) | −3.2 (−18.8 to +17.7) | n/a |
| S vs A0 | Descriptive | 0.0 (−9.5 to +11.5) | −4.7 (−13.1 to +8.6) | n/a |

| C1 vs A0, descriptive setting | A0 | C1 | Difference (CI) |
|---|---|---|---|
| Majority, 0.5 FA/h target | 26.0% at 0.520 FA/h | 40.2% at 0.520 | +14.2 (+4.9 to +23.9) |
| Published, 1 FA/h target | 47.3% at 1.048 | 75.5% at 0.928 | +28.2 (+10.1 to +43.2) |
| Published, 0.5 FA/h target | 37.9% at 0.519 | 59.1% at 0.609 | +21.2 (+13.2 to +27.7); FA/h is higher |

- **Limitations:**
  - C1's lower bound is +1.1 points, and it may not survive multiplicity correction.
  - Patient and fold dominance: fold 3 supplies +54 of C1's net +68 events. Patient 41 is +26, and patient 16 falls by 13. Fold 4 is worse than A0 (−10 events).
  - C0 and C1 differ from window-level arms in labels and scoring, so only C1 vs C0 isolates spike features.
  - The A0 reproduction gate first failed at tolerance 1e-9 (maximum difference 5.41e-9) and was relaxed to 1e-6 after that failure, with approval (`METHODOLOGY.md` section 23).
  - Each arm was trained once.

### E10. C/gamma hyperparameter pilot

- **Hypothesis:** C or gamma changes improve A1 and C1.
- **Status of test: exploratory.** A screening gate was fixed in advance, but selection is not fully nested. Outcome is reported as a screen, not a performance estimate.
- **Methods:** 4 non-default configurations per arm on inner folds 1–4, with fold 0 reserved.
- **Dependencies:** E9 inputs.
- **Evaluation:** majority, 1 FA/h target. AUROC and AUPRC were not produced.

| Arm, config | Sensitivity (default) | Short (default) | FA/h (default) | Gate |
|---|---|---|---|---|
| A1 c0p3_gscale | 41.1% (40.9%) | 26.6% (27.3%) | 1.101 (0.962) | Failed |
| A1 c3p0_gscale | 40.2% (40.9%) | 23.0% (27.3%) | 1.135 (0.962) | Failed |
| A1 c1p0_g0p3 | 42.3% (40.9%) | 25.4% (27.3%) | 0.985 (0.962) | Failed |
| A1 c3p0_g0p3 | 40.7% (40.9%) | 25.4% (27.3%) | 0.788 (0.962) | Failed |
| C1 c0p3_gscale | 42.3% (50.0%) | 18.8% (26.2%) | 0.996 (1.193) | Failed |
| C1 c3p0_gscale | 49.5% (50.0%) | 26.2% (26.2%) | 0.996 (1.193) | Failed |
| C1 c1p0_g0p3 | 42.3% (50.0%) | 19.5% (26.2%) | 1.193 (1.193) | Failed |
| C1 c3p0_g0p3 | 46.1% (50.0%) | 23.0% (26.2%) | 0.996 (1.193) | Failed |

- **Success criteria:** 0 of 8 passed the gate.
- **Limitations:** inner-fold values are **not comparable** with E9's five-fold results. C1's default itself exceeded the 1.10 FA/h limit, so C1 comparisons are not like-for-like. A matched-FA follow-up exists in project notes only.

### E11. A1 + C1 fusion, Stage 1

- **Hypothesis:** fusing A1 and C1 helps short seizures.
- **Status of test: pre-specified for F2 only.** F2 vs C1 (majority, 1 FA/h): short-seizure CI above 0, realized FA/h at most 1.10, and overall lower bound at least −2 points. F1 is secondary and F3 exploratory; neither can replace F2. Patient exclusions are post hoc.
- **Methods:** F2 max-rank, F1 calibrated mean, F3 two-gate OR.
- **Dependencies:** E9 predictions and E6 code. Its code is imported by E12, E14, E15.

| Method | Overall (CI of change vs C1) | Short (CI of change vs C1) | FA/h |
|---|---|---|---|
| C1 | 47.4% | 19.4% | 0.966 |
| F2 (primary) | 46.5% (−9.7 to +7.9) | 26.3% (−4.9 to +16.0) | 1.039 |
| F1 (secondary) | 51.4% (−2.0 to +9.8) | 27.7% (0.0 to +14.9) | 0.930 |
| F3 (exploratory) | 48.4% (−1.4 to +3.4) | 22.3% (−0.6 to +5.7) | 1.039 |

- **Success criteria:** **not met** (short CI includes 0, and overall lower bound is below −2).
- **Patient dominance:** F2's net +19 short detections are all patient 16. Excluding that patient from evaluation, F2 and C1 both have short sensitivity 25.4%. F1's net +23 short detections include +16 from patient 16.
- **Limitations:** the hypothesis came from reviewing held-out discordance, so positive-looking numbers are internal only. AUROC and AUPRC for fused scores are unavailable.

### E12. Short-seizure postprocessing

- **Hypothesis:** persistence rules recover short seizures without harming overall performance.
- **Status of test: pre-specified** (C1, majority, 1 FA/h, procedure vs R0-clean): short gain of at least 3 points with CI above 0, realized FA/h at most 1.10, matched-FA gain lower bound above 0, overall lower bound at least −2 points.
- **Methods:** 12 frozen rules for C1 and 8 for A1 (k-of-n, merge-first, short smoothing, channel-first).
- **Dependencies:** E9 predictions, E11 code. Its code is imported by E14.

| Row, majority 1 FA/h | Overall | Short (CI of change) | FA/h |
|---|---|---|---|
| R0-clean, C1 | 47.6% | 20.1% | 0.921 |
| Procedure, C1 | 48.6% | 21.9% (0.0 to +5.1) | 0.948 |
| R0-clean, A1 | 38.4% | 20.1% | 1.048 |
| Procedure, A1 | 38.4% | 20.1% (0 to 0) | 1.048 |

- **Success criteria:** **not met** (gain under 3 points).
- **Limitations:** R0-clean differs slightly from committed C1 (47.6% and 20.1% vs 47.4% and 19.4%) because its grid comes from selection folds only. The two sets of numbers must not be mixed. AUROC and AUPRC are not applicable.

### E13. Preliminary T-BD

- **Purpose:** an early look at T-BD before the full run.
- **Methods:** trained T-BD folds 1–4 with one worker; evaluated T-BD only.
- **Dependencies:** E14's frozen features. Folds 1–4 were later reused in E14 after validation.
- **Results:** identical to E14's T-BD: 0 differing cells across comparison, matched-FA and duration tables (90 rows).
- **Success criteria:** not a separate test.
- **Conclusion:** superseded by E14. Keep its logs as provenance.

### E14. Causal temporal features

- **Hypothesis:** causal temporal context improves short-seizure detection.
- **Status of test: pre-specified for T-BD only** (vs committed C1, majority, 1 FA/h): short gain of at least 3 points at matched FA/h, its 95% lower bound above 0, realized FA/h at most 1.10, and lower bound of the overall difference at least −2 points. T-B and T-D are descriptive ablations and were never selected between. Patient-exclusion analyses are post hoc.
- **Methods:** adds to C1's 68 features: B (baseline deviation, 12 columns), D2 (previous non-overlapping window, 12), T4 (short trend, 12). T-BD has all three (104 features), T-B has B (80), T-D has D2 and T4 (92). Features use only past windows, checked by the gate's causality tests on saved feature matrices.
- **Dependencies:** E9 predictions and features; E11 and E12 code. Used by E15.
- **Evaluation:** official label: exploratory, patient-cross-fitted, not strictly nested.

| Fold | C1 AUROC / AUPRC | T-B | T-D | T-BD |
|---|---|---|---|---|
| 0 | 0.926 / 0.752 | 0.936 / 0.763 | 0.931 / 0.768 | 0.942 / 0.790 |
| 1 | 0.874 / 0.557 | 0.915 / 0.656 | 0.882 / 0.555 | 0.904 / 0.628 |
| 2 | 0.872 / 0.599 | 0.914 / 0.735 | 0.912 / 0.716 | 0.925 / 0.781 |
| 3 | 0.882 / 0.797 | 0.914 / 0.834 | 0.898 / 0.821 | 0.909 / 0.829 |
| 4 | 0.875 / 0.723 | 0.924 / 0.824 | 0.885 / 0.746 | 0.925 / 0.827 |
| **Mean** | **0.886 / 0.686** | **0.921 / 0.762** | **0.902 / 0.721** | **0.921 / 0.771** |

| Protocol, 1 FA/h target | C1 | T-BD | T-B | T-D |
|---|---|---|---|---|
| Majority, overall | 47.4% | 62.6% | 65.0% | 53.3% |
| Majority, short | 19.4% | 45.0% | 46.8% | 27.7% |
| Majority, FA/h | 0.966 | 0.985 | 1.012 | 0.930 |
| Published, overall | 75.5% | 74.8% | 79.4% | 71.8% |
| Published, short | 52.9% | 54.8% | 60.5% | 49.7% |
| Published, FA/h | 0.928 | 0.938 | 0.948 | 0.918 |

**Pre-specified T-BD result, matched FA/h 0.966:**

| Criterion | Result | Limit | Met? |
|---|---|---|---|
| Short gain | +25.2 points | At least +3 | Yes |
| Lower bound of short gain | +1.5 (CI +1.5 to +46.0) | Above 0 | Yes |
| Realized FA/h | 0.985 | At most 1.10 | Yes |
| Lower bound of overall difference | −1.5 (+14.8, CI −1.5 to +32.5) | At least −2 | Yes |

The T-BD pre-specified rule was met. See [section 3](#3-improvement-tracker) and [section 6](#6-evaluation-caveats) before citing it.

- **Limitations:** the fold 1–4 T-BD checkpoints were trained in the main process, whereas fold 0 and the gate used worker processes. Equivalence is expected from fixed seeds and single-threaded maths, but was not tested. AUROC and AUPRC have no CIs.

### E15. Majority vs consensus evaluation

- **Purpose:** post hoc re-scoring of C1 and A0 against two all-3-experts references. No success criterion is defined.
- **Methods:** R330 (`PUBLISHED`, runs of at least 10 s) and R343 (all-3 runs of any length), with unchanged and retuned thresholds. No training.
- **Dependencies:** E7, E9, E14 manifest.
- **Results:** see [section 7](#7-consensus-evaluation-e15). Documented on 2026-11-29 from the saved outputs (`results/consensus_eval/summary.md`, run 2026-11-08 at `55d10e0`); nothing was rerun.

### Conventions for E18–E23 and the light-smoothing experiment

- **Commits.** Each frozen experiment's criteria were committed before its first run; the commit is named in its section. Commit hashes in this document refer to the local research archive (`model-selection-experiments`), which is not pushed.
- **Frozen vs post hoc.** "Frozen" means the criteria sit in the script's `FROZEN` block (and a `frozen_*.json` with its SHA-256) committed before the first run. Anything marked **post hoc** was added after seeing results and cannot meet or fail a criterion.
- **Matched FA/h** is the E14 method: each fold's selected configuration with every fold's threshold moved the same number of grid steps, sensitivity interpolated in log FA/h inside every bootstrap resample, read at the lower of the two realised rates ("lowest realised") unless another point is named. It matches on held-out FA/h, so it is descriptive of the operating curve, not a selection.
- **Exclusions** remove patients from evaluation only; selections are not re-run.
- **All results are retrospective on the 79 patients**, patient-cross-fitted and not strictly nested. A favourable result here would be internal support, never independent confirmation.

### E18. T-B vs T-BD (Part A, existing predictions)

- **Motivation:** T-B, a descriptive ablation in E14, looked better than T-BD under both references and both FA/h targets.
- **Status: frozen post hoc comparison** (criteria committed in `dddf21b` before the first run). T-B was promoted after its held-out results were seen.
- **Frozen criteria:** majority, 1 FA/h, matched FA/h at the lower realised rate: T-B − T-BD at least +2 points with CI lower bound above 0; short lower bound at least −2; T-B realised FA/h at most 1.10. Robustness: point estimate above 0 without 16, 41, both; ahead in at least 3 of 5 folds; top patient under 40% of net gain. Deferred: 5-seed replication and strictly nested evaluation (not run).

| Matched FA/h, 1 FA/h selections | Overall (CI) | Short | Long | Without 16 / 41 / both |
|---|---|---|---|---|
| Majority, 0.985 FA/h | +2.1 (−2.5, +8.2) | +1.4 (−2.4, +6.0) | +2.9 (−4.6, +11.6) | +2.1 / +0.2 / −0.2 |
| Published, 0.938 FA/h | +4.4 (−1.4, +9.8) | +5.5 (−1.9, +11.4) | +3.3 (−2.5, +9.8) | +4.2 / +2.0 / +1.7 |

- **Actual FA/h:** majority T-B 65.0% at 1.012 vs T-BD 62.6% at 0.985; published 79.4% at 0.948 vs 74.8% at 0.938.
- **Robustness:** patient 41 holds 83% of the net +12 majority detections; T-B is ahead in 2 of 5 folds (all of the gain in fold 3); 4 patients gain, 6 lose (sign test p = 0.75).
- **Block design:** adding the difference block to T-B changes fold detections by −2, +1, +1, −12, 0; window AUROC is 0.921 for both.
- **Criteria met:** no (primary lower bound, short lower bound, folds and concentration fail).
- **Interpretation:** neither T-B nor T-BD showed a statistically supported improvement over the other under the tested conditions. T-BD remains the primary model because of its pre-specified E14 result.
- **Files:** `modeling/tb_vs_tbd.py`; `results/tb_vs_tbd/` (`verdict.json`, `frozen_criteria.json`, `matched_fa.csv`, `comparison.csv`, `per_fold.csv`, `influence.csv`, `block_design.csv`, `summary.md`).

### E19. LightGBM on T-B features (LGBM-TB)

- **Hypothesis:** Esther's LightGBM, as the per-channel classifier on T-B's 80 features, beats the per-channel SVC.
- **Status: frozen** (`a579e2c`). Gates: Esther's fold-0 window-level scores reproduced exactly (difference 0.0); her hyperparameters parsed from her branch and matched exactly; bagging (0.8, every iteration) and column sampling (0.8) verified active; temporal causality checks; SVC T-B fold 0 reproduced exactly through the same path.
- **Design:** fixed hyperparameters (500 trees, learning rate 0.05, 31 leaves, minimum 50 per leaf, balanced classes); T-B's per-channel labels and 10,000-positive cap; all negative rows; window score = maximum over channels. 31–35 s per fold, peak memory 3.5 GB.
- **Frozen criteria:** as E18 but at least +3 points over SVC T-B.

| Matched FA/h | Overall (CI) | Short | Long | Without 16 / 41 / both |
|---|---|---|---|---|
| Majority, 1.012 FA/h | +1.0 (−8.5, +8.4) | −0.2 (−13.6, +10.7) | +2.5 (−3.8, +9.3) | +2.1 / +0.3 / +1.4 |
| Majority, 0.75 / 0.5 FA/h | −0.3 / −4.3 | | | |
| Published, 0.948 FA/h | +1.3 (−8.2, +9.8) | +0.8 (−16.0, +13.8) | +1.7 (−3.6, +7.2) | +1.1 / +0.3 / 0.0 |

- **Actual FA/h:** majority 66.5% at 1.039 vs T-B 65.0% at 1.012; published 82.1% at 1.018 vs 79.4% at 0.948. Window AUROC 0.929 vs 0.921.
- **Feature effect (descriptive):** LGBM-TB vs Esther's window-level LightGBM on the original features, +27.4 points (CI +11.2 to +38.2), robust to all exclusions.
- **Criteria met:** no.
- **Interpretation:** a higher window AUROC did not translate into event sensitivity; neither classifier showed a statistically supported improvement over the other on these features.
- **Files:** `modeling/lgbm_channels.py`; `results/lgbm_channels/` (`gates.csv`, `verdict.json`, `matched_fa.csv`, `predictions/`, `froc/` with the LGBM-TB and window-level LightGBM selections, `summary.md`). Training checkpoints are not kept; `evaluate` needs only the saved predictions.

### E23. Fair timing baseline

- **Motivation:** a two-threshold rule (a low threshold opens a candidate alarm, a high threshold confirms it; exploratory E22, not in this repository) looked better than the existing selections, but the existing baseline used slow configurations (smoothing over 7 windows, minimum duration 18–24 s). E23 compares the rule with a single threshold tuned the same way.
- **Status: frozen** (`a463c8d`).
- **Definitions:** an alarm's time is when it can be raised (window completion, past-only smoothing, minimum duration, first confirming second; verified by tests). A **new alarm** has its time at or after onset; an alarm active before onset is **ongoing**. **Timely detection:** a new alarm with credit seconds inside the seizure and onset ≤ alarm time ≤ seizure end. **Standard detection:** a credit second inside the seizure at any time. False alarms are consolidation-free.
- **Design:** three methods with the same 64-configuration grid, threshold grid, scan-down rule and objective (other-fold timely sensitivity at other-fold consolidation-free FA/h at most the target): the existing saved selections, a single threshold re-selected for timeliness, and the two-threshold rule with the frozen offset set.
- **Frozen criteria:** T-B two-threshold − T-B single-timing, timely sensitivity, as E18.
- **Primary result:** −0.7 points (CI −2.3 to +0.1) at matched 1.258 FA/h, majority; published 0.0. The two-threshold rule chose offset 0 (identical to the single threshold) in 3 of 5 folds for T-B and in every fold for T-BD and for T-B under the published reference. **Criteria met: no** (and realised FA/h 1.32 above 1.10).
- **Interpretation:** the two-threshold rule adds nothing once the single threshold is tuned for timeliness; its earlier apparent gain came from the baseline's configuration. Timeliness findings are in section 3 and are separate from the sensitivity claim.
- **Files:** `modeling/timing_baseline.py`; `results/timing_baseline/` (`frozen_criteria.json`, `candidates.parquet`, `selected.csv`, `metrics.csv`, `matched_fa.csv`, `comparison.csv`, `verdict.json`, `summary.md`).


### E24. Literature-to-implementation comparison (descriptive benchmark note)

**This is not a modeling experiment and not part of our primary evaluation.** Nothing was trained, tuned or selected. The numbers below were computed on 2026-11-29 in memory from saved held-out predictions at the existing, pre-selected operating points (no repository script or result file holds them yet; the final evaluation plan would add one). Rows marked *published-style* apply conventions of the published code retrospectively and describe the gap only; they are not achievable or validated performance.

**Sources and what could be verified**
- Tapani KT, Vanhatalo S, Stevenson NJ. *Time-Varying EEG Correlations Improve Automated Neonatal Seizure Detection.* Int J Neural Syst 2019;29:1850030 (DOI 10.1142/S0129065718500302, PMID 30086662). **Abstract only** (via Europe PMC); full text not accessible (subscription; open copy blocked). Verified: 79 term neonates, three experts; median per-patient AUC 0.988 (IQR 0.931–0.998) for the detector against consensus; spike correlation alone 0.933 and time-frequency correlation alone 0.883 (medians).
- Stevenson N, Tapani K, Vanhatalo S. *Hybrid neonatal EEG seizure detection algorithms achieve the benchmark of visual interpretation of the human expert.* EMBC 2019:5991–5994 (DOI 10.1109/EMBC.2019.8857367). **Abstract only.** Verified: two detectors combined with an outlier-detection stage; AUC 0.952 against consensus; expert-level agreement. Its artifact or outlier rejection method could not be read.
- Public code: github.com/ktapani/Neonatal_Seizure_Detection (MIT), read on 2026-11-29: `feats_sda.m`, `compute_results_NJS.m`, `compute_dec.m`, `ch_sda.m`, `freq_corr.m`, `regularity.m` and related scripts.
- **The previously cited ~86.6% event sensitivity at 1 FD/h is unverified.** It does not appear in either abstract, the full texts were not accessible, and it must not be used as an established benchmark. Whether the papers report event sensitivity pooled, as a mean or as a median across patients is also unverified.

**AUROC (descriptive)**

| Model | Mean fold window AUROC (majority labels) | Pooled window AUROC (majority labels) | Pooled per-second AUC, published reference | Median per-patient per-second AUC (IQR), raw scores | *Published-style:* median per-patient AUC, centred 7-window mean |
|---|---|---|---|---|---|
| A0 | 0.798 | 0.798 | 0.820 | 0.805 (0.637–0.911) | 0.871 |
| C1 | 0.886 | 0.884 | 0.922 | 0.948 (0.854–0.976) | not computed |
| T-BD (primary) | 0.921 | 0.914 | 0.935 | 0.952 (0.904–0.983) | 0.977 |
| T-B | 0.921 | 0.916 | 0.941 | 0.961 (0.931–0.980) | not computed |
| LGBM-TB | 0.929 | 0.926 | 0.951 | 0.971 (0.923–0.988) | 0.988 |
| Tapani 2019 detector (abstract) | — | — | — | 0.988 (0.931–0.998) | — |

Per-second AUC: seconds of all-3 events of at least 10 s positive, seconds no expert marked negative, other seconds excluded, 39 patients with events. Causal smoothing (past 3 or 7 windows) did not raise the median per-patient AUC (T-BD 0.948 and 0.932; LGBM-TB 0.962 and 0.937). **The numerical gap in median per-patient AUC disappears for LGBM-TB when centred smoothing and median patient aggregation are applied (0.988), and narrows to 0.011 for T-BD.** This does not show that postprocessing explains the whole gap: whether the published validation scheme, training labels and patient handling are comparable remains unconfirmed, and centred smoothing uses future data.

**Event metrics at our saved published-reference 1 FA/h selections (thresholds chosen on other folds; collar applied afterwards only as a diagnostic)**

| Model | Collar | Pooled sensitivity | Mean / median patient sensitivity | Pooled FD/h | Patient FD/h: zero / p75 / p90 / max (patient) | Patients > 1 FD/h | False-detection duration (s per h) |
|---|---|---|---|---|---|---|---|
| T-BD (primary) | none (primary) | 74.8% | 77.6% / 100% | 0.938 | 45 of 79 / 1.15 / 3.32 / 10.3 (27) | 21 | 104 |
| T-BD | *23 s* | 77.3% | 78.5% / 100% | 0.908 | 45 / 1.15 / 3.32 / 10.3 | 21 | 123 |
| T-B | none | 79.4% | 81.0% / 100% | 0.948 | 46 / 1.25 / 3.30 / 8.9 (7) | 24 | 103 |
| T-B | *23 s* | 81.5% | 81.6% / 100% | 0.938 | 46 / 1.25 / 3.30 / 8.3 | 24 | 125 |
| LGBM-TB | none | 82.1% | 80.2% / 100% | 1.018 | 46 / 1.30 / 3.57 / 12.9 (72) | 24 | 78 |
| LGBM-TB | *23 s* | 83.6% | 80.6% / 100% | 0.998 | 46 / 1.27 / 3.57 / 12.9 | 24 | 99 |
| C1 | none | 75.5% | 74.8% / 100% | 0.928 | 50 / 1.08 / 2.78 / 12.3 (51) | 22 | 87 |
| C1 | *23 s* | 77.0% | 75.7% / 100% | 0.878 | 51 / 1.08 / 2.78 / 12.3 | 22 | 105 |
| A0 | none | 47.3% | 48.7% / 43.2% | 1.048 | 52 / 0.95 / 3.43 / 11.4 (72) | 18 | 81 |
| A0 | *23 s* | 50.0% | 50.0% / 50.0% | 1.018 | 52 / 0.95 / 3.11 / 11.4 | 18 | 104 |

330 events in 39 patients; false detections over all 79 patients (FD/h hours exclude seconds marked by only 1–2 experts). The 7 s collar (the published Temko-detector value) gives intermediate values (T-BD 75.2%, LGBM-TB 82.1%). The median patient sensitivity reaches 100% for every per-channel model because most seizure patients have all their seizures detected; it hides the patients with misses, and the median patient FD/h is 0 for every model while 18–24 patients exceed 1 FD/h.

**Methodological differences**

| Item | Published code (confirmed from the public repository) | Unverified in the paper | Ours |
|---|---|---|---|
| Epochs | 32 s epochs, 4 s step, 64 Hz (Tapani features); 8 s, 4 s step, 32 Hz (Temko features) | — | 12 s windows, 6 s step, 32 Hz main signal; 64 Hz 0.5–30 Hz signal for spike features |
| Alignment and future data | Each 32 s epoch's output is written to its first 4 s (`ch_sda.m`: epochs start every 4 s; `compute_dec.m` repeats each value over 4 one-second samples), so a second's decision uses up to 28 s of later signal | Whether the paper describes it this way | A second's score comes from the earliest-ending window containing it; alarms are raised at window end |
| Smoothing | 3-epoch mean per channel (centred `conv`), maximum over channels, then 3-epoch median filter (`medfilt1`, centred) | — | Causal mean over past windows (1–7) after the channel maximum |
| Detections and collar | Detections shorter than 10 s removed; each detection's end extended by 23 s (7 s for the Temko detector) | — | Minimum duration 0–24 s; no collar |
| Threshold | 1,000 thresholds across all outputs; the operating threshold maximises kappa on the pooled data (`compute_results_NJS.m`); released thresholds stored with the trained models on Zenodo | Whether reported operating points were chosen inside cross-validation | Chosen on the other folds at a target FA/h |
| Reference and scoring | Events: all-3 seconds, runs of at least 10 s; false detections against any expert; hours from 0 or 3 votes; any-overlap matching; per-patient and pooled detection rates and per-patient AUC | Aggregation used for reported event numbers | Identical rules in our published reference (R330) |
| Validation and training | Not determinable from the code | Cross-validation scheme, training labels | 5-fold patient cross-validation; trained on majority (2-of-3) labels |

**Our own look-ahead.** Our detectors are causal at the window level, but **the zero-phase preprocessing filters can use about 0.75–1.75 s of signal past a window's end** (`METHODOLOGY.md` §21.2). The pipeline is therefore not strictly causal, although its look-ahead is much smaller than the published alignment and centred smoothing.

**Genuinely missing features (future work, not implemented before the demo).** Our `helsinki/spike_features.py` ports 10 of the 21 per-channel features of `feats_sda.m` (SNLEO and spike correlation; confirmed: feature 2 is the SD of SNLEO skewness, and our 12 s spike correlation is not degenerate, with a median of 13–14 spikes per channel-window and about 2% of channel-windows at 3 or fewer). Missing, and not alternative names for features we compute:
- **Time-frequency correlation (TFC)** (`freq_corr.m`): correlation of each 1 s slice of a smoothed Wigner–Ville distribution with the next 3 slices after frequency rescaling; the paper's "time-varying" component. Its lower standalone AUC (0.883 vs 0.933 for spike correlation) does not rule out complementary value. **High-priority future direction.**
- **Harmonic distortion** (three values from `estimate_thd_v3`) and a **short-time spectral peak ratio**.
- **Higher-frequency band powers** (relative 12–30 Hz) and a **log-spectrum mean over 0.5–30 Hz**; our main features stop at 12.8 Hz.
- **Amplitude envelope** (mean Hilbert envelope).

All of them need the raw EEG (the 64 Hz wideband signal is not saved); only the new block would have to be extracted. Shorter windows and finer prediction steps also remain future work (deferred 2026-11-29).

**Model freeze (2026-11-29).** **T-BD is the primary model** because of its pre-specified E14 result. **T-B and LGBM-TB are exploratory alternatives.** LGBM-TB showed the highest observed published-reference event sensitivity, 82.1% at 1.018 FD/h, and a median per-patient AUC of 0.971 without centred smoothing; E18 and E19 found no statistically supported improvement of T-B or LGBM-TB over T-BD or SVC T-B, so no statistical superiority is claimed. None of these models is described as equivalent to the published detector.

### LS. Light smoothing (T-BD-S1, T-BD-S3)

- **Motivation:** the saved T-BD selections mostly smooth over 5–7 windows, which delays alarms past many short seizures.
- **Status: frozen post hoc** (criteria and SHA-256 in `results/light_smoothing/frozen_criteria.json`, written before the run). The question came from results on these patients: a pass is internal support only.
- **Design:** the saved selection rule (per held-out fold, on the other four folds: highest sensitivity under the FA/h target) restricted to smoothing 1 (S1) or 3 (S3); minimum duration and merge gap over the full grid; majority reference, 0.5 and 1 FA/h; T-BD (primary comparisons) and T-B (descriptive). Gate: the unrestricted rule reproduces every saved selection and count.
- **Frozen criteria (vs the same model's saved selection, 1 FA/h):** P1 timely short-seizure sensitivity at matched FA/h at least +5 points with CI lower bound above 0; G1 overall sensitivity at least −2 with lower bound at least −5; G2 realised FA/h at most 1.10; G3 at most 3 more patients above 1 FA/h; R1 P1 positive without 16, 41, both; R2 not behind in at least 4 of 5 folds; R3 top patient under 40% of the net gain. Bonferroni-adjusted intervals (2 primary comparisons) are also reported.
- **Result:** **T-BD-S3 met all seven criteria**: timely short +9.0 (CI +4.2 to +15.5), overall +1.2 (CI −1.6 to +5.5); with the adjusted intervals P1's lower bound stays above 0 (+3.5). At its actual cross-fitted point: 61.8% sensitivity at 0.79 FA/h, 46.1% timely, 23.4% timely short, 16 patients above 1 FA/h. T-BD-S1 did not meet the criteria.
- **Interpretation:** a faster postprocessing choice on the same predictions gives earlier alarms for short seizures without a measurable loss of overall sensitivity. T-BD remains the frozen primary model; T-BD-S3 is used by the monitoring station.
- **Files:** `modeling/light_smoothing.py`; `results/light_smoothing/` (`frozen_criteria.json`, `selection_gate.csv`, `gate.csv`, `selected.csv`, `operating_points.csv`, `matched_fa.csv`, `verdict.csv`, `verdict.json`, `summary.md`).

### S3. T-BD-S3 performance profile

- **Purpose:** the full profile of T-BD-S3 before using it in the monitor: window-level discrimination (raw, causal 3-window and own-smoothing scores), event metrics under both references at 0.5, 1, 1.5 and 1.75 FA/h, and comparisons with T-BD, T-B and LGBM-TB. No new model and no new selection method.
- **Verification (all passed):** T-BD-S3 uses the frozen T-BD prediction file (same SHA-256); the selection rule reproduces T-BD's saved selections and light smoothing's T-BD-S3 selections; every operating point reproduces its saved counts; each held-out fold's selection is unchanged when that fold's own rows are scrambled; truncating every recording leaves earlier smoothed scores and alarms unchanged (causality).
- **Monitor:** `results/tbd_s3_profile/selected.csv` holds the per-fold selections the monitor uses (majority, 1 FA/h: smoothing 3, minimum duration 24 s, merge gap 30 s; threshold 1.0221 in folds 0–3 and 0.8362 in fold 4), and `alarms_T-BD-S3_majority_1.parquet` the held-out alarms `monitor.verify` must reproduce.
- **Results:** `results/tbd_s3_profile/summary.md` and `FINAL_EVALUATION.md`.

## 3. Improvement tracker

Every row compares two models under the **same protocol and the same patients**. Window-level and event-level results are separate metrics and don't substitute for each other.

### A0 to C1 to T-BD

| Stage | AUROC | AUPRC | Majority overall | Majority short | Majority FA/h | Published overall | Published short | Published FA/h |
|---|---|---|---|---|---|---|---|---|
| A0 baseline | 0.798 | 0.530 | 33.5% | 16.5% | 1.003 | 47.3% | 28.7% | 1.048 |
| C1 features | 0.886 | 0.686 | 47.4% | 19.4% | 0.966 | 75.5% | 52.9% | 0.928 |
| T-BD temporal | 0.921 | 0.771 | 62.6% | 45.0% | 0.985 | 74.8% | 54.8% | 0.938 |

Protocol targets are 1 FA/h. Published and majority columns are separate evaluations.

| Step | Pre-specified result | Statistical limitations |
|---|---|---|
| A0 to C1 (E9) | Majority +13.8 (CI +1.1 to +26.5), criterion met | Uncorrected over 3 arms; narrow margin; fold 3 and patient 41 contribute most; short-seizure gain not significant |
| C1 to T-BD (E14) | Short +25.2 at matched FA (CI +1.5 to +46.0), all four criteria met | 71% of net gain from patient 16; 89% of net gain in 2/3-only events (see section 6); cross-fitted, not strictly nested |

| Comparison, descriptive | Before | After | FA/h | Difference (CI) |
|---|---|---|---|---|
| C1 to T-BD, published, 1 FA/h | 75.5% | 74.8% | 0.928 to 0.938 | −0.6 (−7.7 to +9.2) |
| C1 to T-BD, published, matched FA 0.928 | 75.5% | Not separately reported | Matched | −0.8 (−10.4 to +12.6) |
| C1 to T-BD, published short, 1 FA/h, matched | 52.9% | Not separately reported | Matched | +1.8 (−11.4 to +22.8) |
| C1 to T-BD, published, 0.5 FA/h | 59.1% | 64.2% | 0.609 to 0.509 | +5.2 (−0.7 to +13.9) |

Window AUROC and AUPRC rose in every fold from C1 to T-BD, but they have no CIs.

### T-B and T-D: exploratory temporal variants

T-B and T-D are **descriptive ablations**. They were not pre-specified candidates, so these rows do not support a claim that either is better than T-BD or C1.

| Comparison | T-B | T-D |
|---|---|---|
| Mean AUROC / AUPRC | 0.921 / 0.762 | 0.902 / 0.721 |
| Majority, 1 FA/h: overall difference (CI) | +17.7 (+3.0 to +35.6), FA/h 1.012 | +5.9 (+1.4 to +10.7), FA/h 0.930 |
| Majority, 1 FA/h, matched FA: short difference (CI) | +26.7 (+3.0 to +48.7) at 0.966 | +8.7 (+0.3 to +14.9) at 0.930 |
| Majority, 1 FA/h, matched FA: overall difference (CI) | +17.1 (+3.3 to +34.7) at 0.966 | +6.4 (−0.9 to +12.3) at 0.930 |
| Published, 1 FA/h: overall difference (CI) | +3.9 (−1.2 to +12.1), FA/h 0.948 | −3.6 (−8.4 to +1.7), FA/h 0.918 |
| Published, 0.5 FA/h: overall difference (CI) | +10.0 (+3.0 to +16.9), FA/h 0.459 vs C1 0.609 | +1.8 (−1.4 to +4.9), FA/h 0.499 |
| Patient 16's share of net majority gain | 63% | 52% |

### E18, E19, E23: no further supported improvement

None of E18, E19 and E23 met its frozen criteria. Among T-BD, T-B and LGBM-TB, none demonstrated a statistically supported improvement over the others under the tested conditions (E18, E19). T-BD stays the primary model because of its pre-specified E14 result, not because it scored highest.

| Majority, 1 FA/h selections | Sensitivity | Short | FA/h | Published sensitivity | Published FA/h |
|---|---|---|---|---|---|
| T-BD (primary) | 62.6% | 45.0% | 0.985 | 74.8% | 0.938 |
| T-B (E14 ablation, E18) | 65.0% | 46.8% | 1.012 | 79.4% | 0.948 |
| LGBM-TB (E19) | 66.5% | 47.1% | 1.039 | 82.1% | 1.018 |

These rows differ in realised FA/h and must not be ranked by sensitivity alone; the matched-FA comparisons in E18 and E19 include 0.

### Timeliness (E23, light smoothing), separate from standard sensitivity

Timeliness is a different question from the original sensitivity claim and does not change it. Definitions are in E23. Latency is measured from seizure onset to when the alarm can actually be raised (12 s window completion, past-only smoothing, minimum duration); **it does not include the zero-phase preprocessing filters, which can look about 0.75–1.75 s past a window's end** (`METHODOLOGY.md` §21.2), so true causal latency is slightly longer.

| T-B, majority, ~1 FA/h (E23) | Existing selection | Timing-tuned single threshold |
|---|---|---|
| Timely sensitivity | 44.5% | 48.6% (matched 1 FA/h: +3.5, CI −0.6 to +8.9) |
| Short-seizure timely sensitivity | 17.6% | 26.3% (matched: **+8.5, CI +3.7 to +13.9**; without 16 / 41 / both +6.5 / +8.8 / +6.7, all lower bounds above 0) |
| Standard sensitivity | 65.0% | 62.4% (matched: **−5.4, CI −12.1 to −1.0**) |
| New alarm within 15 / 30 / 60 s of onset | 3.5 / 12.8 / 44.1% | 5.7 / 26.0 / 43.7% |
| Median latency; paired median difference on seizures both detect | 40 s | 30.5 s; −12 s |
| Detections with an alarm already active before onset | 18.1% | 17.3% |
| Realised consolidation-free FA/h (target 1.0) | 1.012 | **1.258** (selection overshoot out of fold) |
| Alarm burden / false-alarm burden (s per hour) | 478 / 111 | 356 / 48 |

- **T-BD:** short-seizure timely +12.8 (CI +1.7 to +20.1) at matched 1 FA/h; standard −5.7 (CI −22.2 to +2.0); realised FA/h 1.094.
- **Published reference, T-B:** timely +8.5 (CI +1.9 to +16.9) at matched 1 FA/h; standard −12.6 (CI −22.6 to −2.0); realised FA/h 1.507.
- **Reading:** timeliness for short seizures can be improved by choosing faster postprocessing, but only by giving up standard sensitivity at matched FA/h, and the re-tuned selections overshoot their FA/h target out of fold. Timely sensitivity stays below 50% overall because many short seizures end before a 12 s-window detector can complete an alarm. This is an operating choice, not a better detector.

### Why higher sensitivity is not automatically an improvement

- **False-alarm rates differ.** Postprocessing raised SVC from 25.6% to 33.5%, but FA/h also rose from 0.675 to 1.003 (E3). In E10, C1's default reached 50.0% at 1.193 FA/h, above the allowed limit. Sensitivity bought with more false alarms isn't the same as better detection.
- **Protocols differ.** SVC's 47.3% under published and 33.5% under majority are the same detector scored on different events. Only same-protocol comparisons can show model improvement.
- **Patient composition differs.** Patient 16 has 73 events, so moving that one patient can shift pooled sensitivity substantially. T-BD went from 2 to 55 detected events in this patient.
- **Baselines differ.** E12's R0-clean and E9's committed C1 are close but different baselines, and E10 uses inner folds only.

## 4. Unsuccessful experiments

These experiments did not demonstrate meaningful improvement. Each produced useful knowledge, and several still provide code other experiments rely on.

| Approach | Experiment | Result | What we learned |
|---|---|---|---|
| Model ensembling | E6 | 32.1% vs 33.5% at 1.003 FA/h | Averaging or voting across models did not beat the best single model once false alarms were held equal |
| Dual-threshold detection | E8 | No change (CI [0, 0]) | Short seizures are not rescued by bypassing smoothing; the raw thresholds that fit the false-alarm budget sit above their peak scores |
| Hyperparameter tuning | E10 | 0 of 8 passed the gate | Default SVC settings were not the bottleneck; C1's default breaking the FA/h limit shows screens must be like-for-like |
| A1 + C1 fusion | E11 | Short CI −4.9 to +16.0, rule not met | The apparent F2 short gain is entirely patient 16; F2 also trades away overall sensitivity |
| Short-seizure postprocessing | E12 | Short gain under 3 points | Rule-based persistence yields small effects on saved scores; better scores are needed more than better rules |
| T-B over T-BD | E18 | +2.1 (CI −2.5 to +8.2) | The apparent T-B advantage is patient 41 and fold 3 |
| LightGBM per-channel classifier | E19 | +1.0 (CI −8.5 to +8.4) | Higher window AUROC (0.929) did not raise event sensitivity; features matter more than the classifier (+27.4 over window-level LightGBM) |
| Two-threshold confirmation | E23 | No gain over a timing-tuned single threshold | Apparent gains came from alarm consolidation, earlier alarms and an untuned baseline |

## 5. File ownership map

Tags describe the role of a file. **They are not deletion approvals.** A file from an unsuccessful experiment may still be imported by active code.

- **CORE:** required for the current pipeline.
- **SHARED:** used across multiple experiments.
- **HISTORICAL:** important research history.
- **SUPERSEDED:** replaced by a later experiment.

| ID | Source files | Tests | Results | Shared dependencies |
|---|---|---|---|---|
| E0 | `helsinki/` (CORE); `scripts/build_feature_table.py`, `scripts/build_phase2_features.py`, `scripts/check_setup.py` (CORE) | `tests/test_preprocessing.py`, `tests/test_quality.py`, `tests/test_labeling.py`, `tests/test_features.py`, `tests/test_spike_features.py` | `results/folds.csv` (CORE); external `data/processed/` (CORE) | None |
| E1 | `zolboo/` on `origin/main` (HISTORICAL) | None | `zolboo/` on `origin/main` (HISTORICAL) | None |
| E2 | `modeling/run_experiments.py`, `modeling/models.py` (CORE); `modeling/common.py`, `modeling/plot_results.py` (SHARED); `modeling/run_convlstm.py` (HISTORICAL) | None | `results/cv_auroc.csv`, `results/predictions_SVC_set2.parquet`, `results/predictions_RF_set2.parquet`, `results/predictions_ConvLSTM_set2.parquet` (CORE); set 1, KNN and LogReg predictions, `results/convlstm_history.csv`, `results/convlstm_curves.png`, `results/auroc_bar_chart.png` (HISTORICAL) | E0 |
| E3 | `modeling/events.py` (SHARED) | `tests/test_events.py` | `results/events/`, `results/events/postprocess/` (SHARED) | E0, E2 |
| E4 | `modeling/error_analysis.py` (SHARED) | `tests/test_error_analysis.py` | `results/events/error_analysis/` (HISTORICAL) | `modeling/events.py` |
| E5 | `modeling/label_analysis.py` (HISTORICAL) | `tests/test_label_analysis.py` | `results/events/label_analysis/` (HISTORICAL) | `modeling/events.py` |
| E6 | `modeling/ensemble.py` (SHARED) | `tests/test_ensemble.py` | `results/events/ensemble/` (HISTORICAL) | `modeling/events.py`, `modeling/error_analysis.py` |
| E7 | `modeling/protocols.py`, `modeling/phase1_froc.py`, `modeling/phase1_summary.py`, `modeling/phase1_patients.py`, `modeling/phase1_short_seizures.py` (SHARED); latency analysis removed (superseded by E23 and E24 timing) | `tests/test_protocols.py`, `tests/test_phase1.py` | `results/phase1/` (SHARED) | `modeling/events.py` |
| E8 | `modeling/dual_threshold.py` (SHARED) | `tests/test_dual_threshold.py` | `results/dual_threshold/` (HISTORICAL) | `modeling/events.py`, `modeling/protocols.py` |
| E9 | `modeling/phase2_features.py`, `modeling/phase2_evaluate.py` (CORE); `helsinki/spike_features.py` (CORE); `modeling/phase2_window_summary.py` (HISTORICAL) | `tests/test_phase2.py` | `results/phase2/`, `results/phase2/predictions/predictions_C1_phase2.parquet`, `results/phase2/predictions/channel_scores_C1.npy`, `results/phase2/froc/selected.csv` (CORE); `results/phase2/cv_auroc.csv` (SUPERSEDED) | `modeling/events.py`, `modeling/protocols.py`, `modeling/models.py`, `modeling/dual_threshold.py` |
| E10 | `modeling/hp_pilot.py` (HISTORICAL) | `tests/test_hp_pilot.py` | `results/hp_pilot/` (HISTORICAL) | `modeling/phase2_features.py`, `modeling/phase2_evaluate.py`, `modeling/models.py` |
| E11 | `modeling/short_fusion.py` (SHARED) | `tests/test_short_fusion.py` | `results/short_fusion/` (HISTORICAL) | `modeling/ensemble.py`, `modeling/phase2_evaluate.py` |
| E12 | `modeling/short_postprocess.py`, `modeling/short_postprocess_rules.py` (SHARED) | `tests/test_short_postprocess.py` | `results/short_postprocess/` (HISTORICAL) | `modeling/short_fusion.py`, `modeling/phase2_evaluate.py` |
| E13 | Removed (superseded by E14; identical results) | None | None | None |
| E14 | `modeling/temporal_c1.py`, `modeling/temporal_features.py` (CORE) | `tests/test_temporal_c1.py`, `tests/test_temporal_features.py` | `results/temporal_c1/` (CORE): `primary_verdict.json`, `comparison.csv`, `matched_fa.csv`, `duration_bins.csv`, `per_patient.csv`, `summary.md`, `run_manifest.json`, `checkpoints/`, `predictions/` | `modeling/short_fusion.py`, `modeling/short_postprocess.py`, `modeling/phase2_features.py`, `modeling/phase2_evaluate.py` |
| E15 | `modeling/consensus_evaluate.py` (CORE) | `tests/test_consensus_evaluate.py` | `results/consensus_eval/` (completed 2026-11-08) | `modeling/short_fusion.py`, `modeling/phase2_evaluate.py`, `modeling/phase1_froc.py` |

| E18 | `modeling/tb_vs_tbd.py` (SHARED: saved predictions and selections of every model, matched-FA comparisons, bootstrap) | None | `results/tb_vs_tbd/` | `modeling/short_fusion.py`, `modeling/phase2_evaluate.py` |
| E19 | `modeling/lgbm_channels.py` | `tests/test_lgbm_channels.py` | `results/lgbm_channels/` | `modeling/phase2_features.py`, `modeling/temporal_c1.py`, `modeling/tb_vs_tbd.py`; `lightgbm==4.6.0` |
| E23 | `modeling/timing_baseline.py` (SHARED: alarm timing and the two-threshold rule) | `tests/test_timing_baseline.py` | `results/timing_baseline/` | `modeling/tb_vs_tbd.py` |
| E24 | `modeling/final_evaluation.py`, `modeling/final_figures.py`, `modeling/operating_point_search.py` | `tests/test_final_evaluation.py` | `results/final_evaluation/`, `results/operating_points/` | `modeling/tb_vs_tbd.py`, `modeling/timing_baseline.py` |
| LS | `modeling/light_smoothing.py` | `tests/test_light_smoothing.py` | `results/light_smoothing/` | `modeling/final_evaluation.py`, `results/operating_points/` |
| S3 | `modeling/tbd_s3_profile.py` | `tests/test_tbd_s3_profile.py` | `results/tbd_s3_profile/` (including the monitor's selection and reference alarms) | `modeling/light_smoothing.py`, `modeling/final_evaluation.py` |
| Monitor | `monitor/` | `python -m monitor.verify` | reads `results/tbd_s3_profile/selected.csv` | `modeling/events.py` |

**Do not edit without review:** these 13 files are hashed into the E14 fingerprint, and any change makes the official checkpoints unusable: `modeling/temporal_c1.py`, `modeling/temporal_features.py`, `modeling/phase2_features.py`, `modeling/phase2_evaluate.py`, `modeling/phase1_froc.py`, `modeling/events.py`, `modeling/protocols.py`, `modeling/short_fusion.py`, `modeling/short_postprocess.py`, `modeling/short_postprocess_rules.py`, `modeling/dual_threshold.py`, `modeling/models.py`, `modeling/common.py`.

## 6. Evaluation caveats

### Window-level versus event-level metrics

AUROC and AUPRC describe how well windows are ranked. Sensitivity and FA/h describe what a clinician would see. They can disagree:
- ConvLSTM leads on window AUROC in E2 but trails SVC at event level in E3 (30.9% vs 33.5%).
- A1's AUROC and AUPRC rose in all five folds, but its event-level gain did not meet the criterion in E9.

### Majority versus published consensus protocols

- Majority uses at least 2 of 3 experts and has 492 events; published uses all 3 experts with runs of at least 10 s and has 330 events, with lenient false-alarm counting and different hours.
- **Sensitivity is not comparable across these protocols.** C1 at 47.4% majority and 75.5% published is the same detector scored on different events.
- Only same-protocol differences between models count as model improvement.

### Cross-fitted versus strictly nested evaluation

Event-level results since E3 are cross-fitted. Selection-fold scores come from models trained on the held-out fold's patients, and the threshold grid pools all folds. Baselines share these limits, so comparisons are like-for-like, but absolute numbers can be optimistic. E10 and E11 document this directly. Strict nesting needs extra retraining and has not been done.

### Patient 16's influence on temporal improvements

Patient 16 has 73 majority events in about 1.6 hours of recording, and the patient's seizures are short (median duration 23 s, from the session analysis noted below).

| Model | Patient 16 detected (C1: 2 of 73) | Net change in patient 16 | Share of net gain |
|---|---|---|---|
| T-BD | 55 | +53 | 71% |
| T-B | 57 | +55 | 63% |
| T-D | 17 | +15 | 52% |

Patient 16 false alarms: T-BD 2 (C1: 2), T-B 2, T-D 7. Excluding patient 16 from evaluation at matched FA/h, T-BD's short-seizure gain is +8.5 (CI −0.6 to +21.7) and overall gain +4.9 (CI −3.7 to +13.4). Removing the patient from selection as well gives short +9.1 (CI +0.5 to +21.4). The post hoc leave-one-patient-out short gain stays positive throughout.

In the same session analysis, T-BD's alarms covered 47.7% of patient 16's recording, against 1.7% for C1, so some detections may be chance overlap with very frequent seizures. Alarms were 41 separate detections, each overlapping at most 2 events.

Patient 64 is a smaller, separate concern: T-BD detected all 12 of the patient's short seizures but raised 15 false alarms (C1: 0) in about 1.8 hours.

### Concentration of improvements in 2/3-only expert annotations

Exploratory analysis at majority, 1 FA/h. **These figures were computed in the 2026-11-08 session from saved predictions and annotations, and were printed but not saved to a repository file.**

| Model | Net detections vs C1 | 2/3-only events | Any unanimous events | Unanimous ≥10 s: added / lost | Net, unanimous ≥10 s, excluding patient 16 |
|---|---|---|---|---|---|
| T-BD | +75 | +67 (89%) | +8 (11%) | 25 / 19 | −2 |
| T-B | +87 | +71 (82%) | +16 (18%) | 26 / 12 | +6 |
| T-D | +29 | +20 (69%) | +9 (31%) | 17 / 9 | +6 |

The 192 "2/3-only" events never reach all-3 agreement. These data cannot separate real subtle seizures from a detector firing on ambiguous activity; that needs expert adjudication. This concentration is why T-BD's majority gain doesn't appear in the published protocol at 1 FA/h.

### Exploratory versus pre-specified tests

- **Pre-specified:** E8 (not met), E9's A1/C0/C1 vs A0 (C1 met), E11's F2 (not met), E12's procedure (not met), E14's T-BD (met).
- **Exploratory or descriptive:** E2–E7, E10, E13, E15, E11's F1 and F3, T-B and T-D, all patient-exclusion analyses, and all breakdowns by expert support.
- Exploratory positive results are internal evidence only. Multiple comparisons were made across the project without correction.

## 7. Consensus evaluation (E15)

**Post hoc, secondary, no success criterion.** Documented on 2026-11-29 from `results/consensus_eval/` (evaluation run 2026-11-08, `git_head` `55d10e0`, 2,000 bootstrap resamples; reproduction gate passed: `gate.json`, `reproduction_check_330.csv`, `reference_check_343.csv`). Nothing was rerun. The models were trained on majority-derived labels; detection is causal with no collar, so these numbers are **not directly comparable with published cSDR values**. R330 and R343 contain different events and must not be pooled or compared as if one improved on the other.

| Reference | Events | False alarm | FA/h hours |
|---|---|---|---|
| R330 (`PUBLISHED`) | runs of all-3 seconds lasting at least 10 s (330; shorter runs ambiguous) | detection overlapping no second marked by any expert | evaluable seconds that are not ambiguous |
| R343 | runs of all-3 seconds, any length (343) | as R330 | as R330 |

Threshold sources: **unchanged** = each model's majority-selected Phase 1/2 configuration and threshold; **retuned** = configuration and threshold re-selected on the other folds under the all-3 reference (for R330 this is the saved published-protocol selection, so its C1 and A0 rows equal the published columns of section 3).

| Reference, thresholds, target | A0 sensitivity (CI), FA/h | C1 sensitivity (CI), FA/h | C1 − A0 (CI) | Short-seizure difference CI | FA/h difference CI |
|---|---|---|---|---|---|
| R330, unchanged, 1 | 43.3% (30.0–60.8), 0.749 | 68.2% (57.4–78.7), 0.868 | +24.8 (+10.9 to +36.0) | +4.2 to +36.3 | −0.302 to +0.504 |
| R330, unchanged, 0.5 | 37.0% (24.1–54.3), 0.449 | 58.5% (47.6–71.7), 0.459 | +21.5 (+11.8 to +29.2) | +8.4 to +36.9 | −0.203 to +0.207 |
| R330, retuned, 1 | 47.3% (33.0–64.7), 1.048 (above target) | 75.5% (62.0–85.3), 0.928 | +28.2 (+10.1 to +43.2) | +1.8 to +42.3 | −0.592 to +0.312 |
| R330, retuned, 0.5 | 37.9% (25.8–55.0), 0.519 (above target) | 59.1% (48.9–72.1), 0.609 (above target) | +21.2 (+13.2 to +27.7) | +11.6 to +33.1 | −0.270 to +0.468 |
| R343, unchanged, 1 | 42.0% (29.0–59.3), 0.749 | 65.9% (53.7–77.3), 0.868 | +23.9 (+9.8 to +35.2) | +3.3 to +34.8 | −0.302 to +0.504 |
| R343, unchanged, 0.5 | 35.6% (23.3–52.7), 0.449 | 56.6% (45.2–70.2), 0.459 | +21.0 (+11.2 to +28.7) | +7.5 to +36.0 | −0.203 to +0.207 |
| R343, retuned, 1 | 46.9% (33.1–64.3), 1.038 (above target) | 72.6% (57.3–83.8), 0.998 | +25.7 (+7.4 to +41.1) | −0.6 to +39.6 | −0.482 to +0.379 |
| R343, retuned, 0.5 | 35.3% (23.1–52.7), 0.489 | 60.9% (48.9–72.8), 0.459 | +25.7 (+13.6 to +34.5) | +9.5 to +38.1 | −0.338 to +0.232 |

- **Short seizures (R330, unchanged, 1 FA/h):** A0 34 of 157 (21.7%), C1 69 of 157 (43.9%).
- **Concentration:** fold 3 supplies +59 of C1's net +82 detections under R330 with unchanged thresholds (A0 38 of 143, C1 97 of 143 in that fold); folds 0, 1, 2 and 4 change by +10, +5, +5 and +3.
- **Interpretation:** C1's advantage over A0 seen under the majority reference (E9) holds under both all-3 references and both threshold sources, with intervals excluding 0 for overall sensitivity everywhere and for short seizures everywhere except R343 retuned at 1 FA/h. Several retuned A0 selections exceed their FA/h target, so their rows overstate A0 slightly at that target. T-BD and the later models were not part of E15; their published-reference results are in E14, E18, E19 and E24.
- **Files:** `modeling/consensus_evaluate.py`; `results/consensus_eval/` (`summary.md`, `reference_definitions.csv`, `R330_published_ge10s/`, `R343_all3_no_min/` with `unchanged_thresholds/` and `retuned_thresholds/` each holding `comparison.csv`, `operating_points.csv`, `per_fold.csv`, `per_patient.csv`, `selected.csv`; `run_manifest_evaluate.json`).

## 8. Known gaps and inconsistencies

| Item | Detail |
|---|---|
| Expert-support breakdown | Computed in session and not saved to a repository file (section 6) |
| E1 results | From project notes only; the extension code was deleted |
| E10 matched-FA follow-up | Exists in project notes only |
| E10 vs E9 | Inner-fold defaults are not the five-fold E9 values |
| E12 baseline | R0-clean differs slightly from committed C1 |
| `results/phase2/cv_auroc.csv` | Holds C1 only; `results/phase2/cv_auroc_all_arms.csv` is the complete table |
| T-BD figures | The +15.2 and +25.5 operating-point differences and +14.8 and +25.2 matched-FA differences are both correct but answer different questions; the pre-specified rule uses matched FA |
| Documentation | `modeling/README.md` explains the window-level models (E2) and lists the run commands of the later experiments; their results are in this file and `FINAL_EVALUATION.md` |
| AUROC and AUPRC | No CIs exist for any model; E6, E10, E11 and E12 did not compute them |
| E15 status | Documented on 2026-11-29 from the saved outputs of the 2026-11-08 run (section 7); not rerun. E15 covers C1 and A0 only |
| Tests | `tests/test_phase2.py` has 3 failures caused by low free disk (it refuses to restore an EEG file); unrelated to the later experiments |

### Errata and corrected files

| File | Problem | Authoritative replacement |
|---|---|---|
| `results/lgbm_channels/verdict.json` | `label` field carried E18's wording | Regenerated from the saved tables; only `label` changed (checked) |
| `results/tb_vs_tbd/` first run | Tables saved under internal names (`matched.csv`, `duration.csv`, `operating.csv`) | Re-run with unchanged frozen criteria (same SHA-256); the misnamed files were removed before the first commit |
