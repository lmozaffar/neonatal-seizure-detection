# Final Evaluation: Neonatal Seizure Detection on the Helsinki Dataset

Evaluation of the frozen models (2026-11-29) from saved held-out predictions. Nothing was trained, no threshold was searched, and no EEG was restored. All numbers come from `results/final_evaluation/` unless a line names another source. The experiment history behind these models is in [`EXPERIMENTS.md`](EXPERIMENTS.md).

**Reproduce:** `.venv/bin/python -m modeling.final_evaluation` (about 2 min), then `.venv/bin/python -m modeling.final_figures`. Tests: `tests/test_final_evaluation.py`. The run first reproduces every saved operating point (20 of 20 matched, `tables/gate.csv`) and writes nothing else if any differs. `manifest.json` records the git commit and input hashes. The exploratory section 14 uses additional cross-fitted selections (`modeling.operating_point_search`, then `final_evaluation --extended`), preceded by its own reproduction check. Section 16 (T-BD-S3) comes from `modeling.light_smoothing` and `modeling.tbd_s3_profile`.

## 1. Scope, roles and how to read this report

| Model | Role | Features and classifier |
|---|---|---|
| A0 | Baseline | Window-level SVC, 174 features |
| C1 | Pre-specified step (E9) | Per-channel SVC, 68 channel features incl. spike features |
| **T-BD** | **Primary model** (pre-specified E14 result) | C1 + causal baseline-deviation and difference features |
| T-B | Exploratory alternative | C1 + causal baseline-deviation features |
| LGBM-TB | Exploratory alternative | T-B features, per-channel LightGBM |

- **Primary results are real-time (causal):** the existing postprocessing (past-only smoothing, minimum duration, merge gap), no centred smoothing, no collar. Published-style non-causal diagnostics are kept in section 11 and never mixed into primary tables.
- **Operating points** are the models' saved **cross-fitted** selections: for each held-out fold, postprocessing and threshold chosen on the other four folds for a target of 1 or 0.5 false alarms per hour (FA/h). Target, actual and matched FA/h are reported separately; **actual FA/h is the number to read**.
- **No 0.25 FA/h selection exists.** 0.25 FA/h appears only on descriptive threshold-sweep curves (section 3). A cross-fitted selection would need `modeling.phase1_froc.run_model` at a 0.25 target for each model and reference (about 40 min); it has not been run.
- **References:** majority (a second is seizure when at least 2 of 3 experts mark it; 492 events, 46 patients) and published (all 3 experts, runs of at least 10 s; 330 events, 39 patients; false alarms against any expert mark; hours exclude 1–2-expert seconds).
- **Confidence intervals:** 95% patient-bootstrap, 2,000 resamples, seed 0, all 79 patients (events and false alarms resampled together).
- **Pre-specified vs post hoc:** only E9 (C1 vs A0) and E14 (T-BD vs C1) are pre-specified improvements. Everything else here is descriptive or exploratory.

## 2. Overall performance (primary, causal)

| Reference, target | Model | Sensitivity (95% CI) | Short < 60 s | Long ≥ 60 s | Actual FA/h (95% CI) | Patients with seizures, none detected |
|---|---|---|---|---|---|---|
| Majority, 1 | A0 | 33.5% (24.2–46.2) | 16.5% | 55.6% | 1.003 (0.61–1.46) | 17 of 46 |
| Majority, 1 | C1 | 47.4% (31.9–62.9) | 19.4% | 83.6% | 0.966 (0.63–1.41) | 6 |
| Majority, 1 | **T-BD** | **62.6% (52.4–73.2)** | **45.0%** | 85.5% | **0.985 (0.63–1.46)** | 6 |
| Majority, 1 | T-B | 65.0% (54.2–74.4) | 46.8% | 88.8% | 1.012 (0.65–1.49) | 6 |
| Majority, 1 | LGBM-TB | 66.5% (54.1–76.7) | 47.1% | 91.6% | 1.039 (0.70–1.43) | 6 |
| Majority, 0.5 | A0 / C1 / **T-BD** / T-B / LGBM-TB | 26.0% / 40.2% / **45.7%** / 53.5% / 48.6% | 7.6 / 14.7 / **26.3** / 32.4 / 23.0% | 50.0 / 73.4 / **71.0** / 80.8 / 81.8% | 0.520 / 0.520 / **0.511** / 0.438 / 0.602 | 19 / 10 / **8** / 8 / 7 |
| Published, 1 | A0 | 47.3% (33.7–64.8) | 28.7% | 64.2% | 1.048 (0.58–1.60) | 14 of 39 |
| Published, 1 | C1 | 75.5% (62.3–85.1) | 52.9% | 96.0% | 0.928 (0.57–1.40) | 4 |
| Published, 1 | **T-BD** | **74.8% (65.6–85.1)** | **54.8%** | 93.1% | **0.938 (0.62–1.30)** | 4 |
| Published, 1 | T-B | 79.4% (68.6–87.9) | 60.5% | 96.5% | 0.948 (0.63–1.31) | 3 |
| Published, 1 | LGBM-TB | 82.1% (69.8–90.6) | 63.7% | 98.8% | 1.018 (0.63–1.52) | 3 |
| Published, 0.5 | A0 / C1 / **T-BD** / T-B / LGBM-TB | 37.9% / 59.1% / **64.2%** / 69.1% / 70.3% | 14.0 / 36.3 / **45.9** / 44.6 / 43.3% | 59.5 / 79.8 / **80.9** / 91.3 / 94.8% | 0.519 / 0.609 / **0.509** / 0.459 / 0.749 | 16 / 7 / **4** / 4 / 4 |

Full table with all CIs: `tables/overall.csv`. Several selections overshoot their target out of fold (LGBM-TB 1.039 and 0.602 majority, 0.749 published at 0.5; C1 0.609 published at 0.5), which flatters their sensitivity at that target.

**Pre-specified and exploratory comparisons** (saved, not recomputed; `tables/pairwise_saved.csv`):

| Comparison | Status | Majority, 1 FA/h (95% CI) | Published, 1 FA/h (95% CI) |
|---|---|---|---|
| C1 − A0 (E9) | Pre-specified, met | +13.8 (+1.1 to +26.5), selected points | +28.2 (+10.1 to +43.2) |
| T-BD − C1 (E14) | Pre-specified (short at matched FA), met | short +25.2 (+1.5 to +46.0); overall +14.8 (−1.5 to +32.5), matched 0.966 FA/h | overall −0.8 (−10.4 to +12.6), matched 0.928 |
| T-B − T-BD (E18) | Exploratory, not supported | +2.1 (−2.5 to +8.2), matched 0.985 | +4.4 (−1.4 to +9.8) |
| LGBM-TB − SVC T-B (E19) | Exploratory, not supported | +1.0 (−8.5 to +8.4), matched 1.012 | +1.3 (−8.2 to +9.8) |

**T-BD remains the primary model** because of its pre-specified E14 result. **T-B and LGBM-TB are exploratory alternatives**: LGBM-TB showed the highest observed published-reference sensitivity, 82.1% at 1.018 FD/h, and a median per-patient AUC of 0.971 without any non-causal smoothing (section 11), but no statistically supported improvement over T-BD or SVC T-B was shown.

## 3. FROC and ROC curves

- `figures/froc_majority.png`, `figures/froc_published.png`: **lines are descriptive threshold sweeps** (every fold's threshold moved together along its grid; this looks at held-out FA/h and is not a selection); **points are the cross-fitted 1 and 0.5 FA/h selections** with 95% CIs.
- `figures/roc.png`: pooled window-level ROC (majority labels) and pooled per-second ROC (published reference), raw causal scores.
- **Descriptive sweep at 0.25 FA/h** (not a validated operating point; `tables/low_fa_sweep.csv`): majority T-BD 36.7% (short 16.1%), T-B 30.8%, LGBM-TB 30.1%, C1 33.8%, A0 20.0%; published T-BD 50.2%, T-B 44.8%, LGBM-TB 61.8%, C1 55.2%, A0 30.0%.

## 4. Duration and expert agreement

Sensitivity at 1 FA/h with 95% CIs by duration (<30, 30–60, 60–120, 120–180, 180+ s) and agreement: `tables/strata.csv`, `figures/duration_majority.png`, `figures/duration_published.png`.

| Majority, 1 FA/h, by expert agreement | A0 | C1 | T-BD | T-B | LGBM-TB |
|---|---|---|---|---|---|
| 2 of 3 only (192 events) | 18.8% | 17.2% | 52.1% | 54.2% | 50.5% |
| Partly all 3, ≤ 50% of seconds (21) | 19.0% | 23.8% | 33.3% | 42.9% | 42.9% |
| Mostly all 3, > 50% (279) | 44.8% | 69.9% | 72.0% | 74.2% | 79.2% |

Most of T-BD's majority-reference advantage over C1 sits in 2-of-3-only seizures, which the published reference does not count (E14 caveat).

## 5. Patient-level sensitivity and false alarms

`tables/patients.csv`, `figures/patients.png`. Majority, 1 FA/h, 46 patients with seizures, 79 for false alarms:

| Model | Mean / median patient sensitivity | Patients with no false alarm | Patients > 1 FA/h | Highest patient FA/h |
|---|---|---|---|---|
| A0 | 39.8% / 25.7% | 49 | 21 | 11.9 |
| C1 | 60.8% / 67.4% | 44 | 22 | 12.3 |
| **T-BD** | **66.6% / 79.9%** | **48** | **19** | **8.5** |
| T-B | 67.4% / 80.2% | 45 | 21 | 9.7 |
| LGBM-TB | 68.7% / 83.0% | 40 | 27 | 8.9 |

False alarms are concentrated: most patients have none, and about a quarter exceed 1 FA/h.

## 6. Robustness to influential patients (fixed operating points)

Sensitivity at 1 FA/h with patients removed from evaluation only (`tables/robustness.csv`):

| Model | Majority: all / −16 / −41 / −both | Published: all / −16 / −41 / −both |
|---|---|---|
| A0 | 33.5 / 35.8 / 35.7 / 38.7% | 47.3 / 46.9 / 53.8 / 53.6% |
| C1 | 47.4 / 55.1 / 45.2 / 53.5% | 75.5 / 78.0 / 73.8 / 76.8% |
| **T-BD** | **62.6 / 60.4 / 63.8 / 61.6%** | **74.8 / 75.2 / 76.0 / 76.4%** |
| T-B | 65.0 / 62.8 / 64.3 / 61.6% | 79.4 / 79.6 / 78.2 / 78.3% |
| LGBM-TB | 66.5 / 65.2 / 64.9 / 63.2% | 82.1 / 82.1 / 79.6 / 79.5% |

Patient 16 (73 events, mostly 2-of-3, short) favours the temporal models under majority; without patients 16 and 41 the gap between T-BD, T-B and LGBM-TB narrows to 1.6 points.

## 7. Timeliness and latency (real-time view)

**Alarm availability** = when the alarm can actually be raised: the end of the 12 s window that completes it, with past-only smoothing and the minimum-duration confirmation (`modeling.events.match`). The zero-phase preprocessing filters use **0.75–1.75 s of later EEG** (`METHODOLOGY.md` §21.2); the exact delay cannot be reconstructed per alarm, so every timeliness figure is also given with all alarms delayed by 0.75 and 1.75 s.

Definitions: **standard** = a flagged second inside the seizure (any time); **timely** = a *new* alarm (raised at or after onset) available no later than seizure end; **within X s** = new alarm ≤ onset + X; **ongoing** = credited only through an alarm raised before onset; **late only** = detected, no ongoing alarm, first new alarm after the seizure ended.

| Majority, 1 FA/h | A0 | C1 | **T-BD** | T-B | LGBM-TB |
|---|---|---|---|---|---|
| Standard sensitivity | 33.5% | 47.4% | **62.6%** | 65.0% | 66.5% |
| Timely sensitivity (no delay / +0.75 s / +1.75 s) | 23.6 / 23.6 / 23.4% | 40.4 / 39.8 / 38.8% | **42.3 / 41.9 / 40.4%** | 44.5 / 44.3 / 43.3% | 42.9 / 42.5 / 41.5% |
| Short-seizure timely (no delay / +1.75 s) | 6.8 / 6.5% | 10.1 / 7.9% | **15.1 / 12.6%** | 17.6 / 15.5% | 12.2 / 10.1% |
| New alarm within 15 / 30 / 60 s of onset | 1.8 / 6.7 / 20.5% | 0.6 / 8.7 / 31.5% | **3.7 / 11.8 / 43.1%** | 3.5 / 12.8 / 44.1% | 2.6 / 11.0 / 42.5% |
| Latency median (IQR), detected with a new alarm | 45.5 s (32–66) | 46 s (35–65) | **44 s (32–57)** | 40 s (31–55) | 47 s (35–58) |
| Detected only through an ongoing alarm / late only | 32 / 23 | 18 / 17 | **45 / 57** | 58 / 48 | 65 / 54 |
| Consolidation-free FA/h | 1.003 | 0.966 | **0.985** | 1.012 | 1.039 |
| False-alarm duration / total alarm burden (s per h) | 74 / 309 | 101 / 388 | **109 / 464** | 111 / 478 | 118 / 492 |

- **Paired latency vs T-BD** on seizures both detect with a new alarm (`tables/latency_pairs.csv`, median difference, 95% CI): A0 +6 s (0 to +12), C1 0 s (−6 to +6), T-B 0 s (−6 to 0), LGBM-TB 0 s (−3 to 0). No model is materially faster than T-BD.
- **Published reference:** timely 27.3% (A0), 51.5% (C1), **49.4% (T-BD)**, 48.8% (T-B), 47.6% (LGBM-TB) at 1 FA/h; `tables/timeliness.csv`.
- **The look-ahead bound matters little** (at most −2.5 points for short seizures), but it is not zero: the pipeline is causal at the window level, not strictly causal.
- **Most short seizures do not receive a timely alarm** (12–18% even for the temporal models): with 12 s windows, smoothing and 12–24 s minimum durations, the median new alarm comes about 40–47 s after onset, longer than most short seizures. A timeliness-tuned postprocessing improves short-seizure timeliness at a cost in standard sensitivity (E23, documented separately in `EXPERIMENTS.md`).

## 8. Seizure-burden sensitivity

Share of evaluable reference-seizure seconds covered (`tables/overall.csv`, `tables/patients.csv`, `figures/burden.png`). **Annotated coverage** counts flagged seconds (including seconds flagged before the alarm could be raised); **availability coverage** counts only seconds at or after the alarm time, within the alarm's span (no retrospective credit).

| 1 FA/h | A0 | C1 | **T-BD** | T-B | LGBM-TB |
|---|---|---|---|---|---|
| Majority: annotated / availability | 37.3 / 31.7% | 55.7 / 46.6% | **62.1 / 51.8%** | 65.2 / 55.6% | 67.8 / 57.7% |
| Published: annotated / availability | 48.2 / 42.8% | 72.8 / 63.5% | **73.6 / 64.0%** | 76.7 / 67.5% | 78.9 / 70.2% |

About a sixth of the covered seizure time is credited only retrospectively, before the alarm existed.

## 9. Real-time error analysis (descriptive)

Held-out labels are used only to describe; nothing was tuned. Definitions are in the `modeling/final_evaluation.py` docstring; categories are mutually exclusive (first match).

**Missed seizures, majority reference, 1 FA/h** (`tables/missed_categories.csv`, `figures/errors.png`):

| Category | T-BD (184 missed) | T-B (172) | LGBM-TB (165) |
|---|---|---|---|
| M1 smoothed score crossed the threshold, run shorter than the minimum duration | 24 | 24 | 39 |
| M2 only the unsmoothed score reached the threshold (strong but brief) | 76 | 79 | 99 |
| M3 sustained subthreshold evidence | 0 | 0 | 0 |
| M4 threshold reached only after the seizure ended (within 60 s) | 12 | 13 | 3 |
| M5 weak transient elevation | 2 | 1 | 2 |
| M6 no meaningful elevation (below the background 95th percentile) | 70 | 55 | 22 |

- **By duration (T-BD):** of 116 missed seizures under 30 s, 43 are M2, 49 M6, 11 M1, 11 M4 and 2 M5; long misses are few (18 of 184 are 120 s or longer).
- **Caution on M1 and M2:** in background EEG the unsmoothed score crosses the fold threshold **17–31 times per hour**, and the smoothed score 5–7 times per hour, against about 1 alarm per hour after the minimum-duration rule (`tables/background_crossings.csv`). Brief threshold crossings are therefore common in non-seizure EEG; recovering M1/M2 seizures by relaxing smoothing or minimum duration would add false alarms roughly in proportion (consistent with E8 and E12).
- **No sustained subthreshold evidence (M3 = 0)** among missed seizures for any model.
- **Detected but not timely** (`tables/untimely_categories.csv`): T-BD 43 credited only through an alarm raised before onset (L1) and 57 with evidence during the seizure but confirmation after it ended (L2); T-B 53 / 48; LGBM-TB 62 / 54.

**Channel-specific temporal consistency of alarms** (majority, 1 FA/h; `tables/channel_consistency.csv`):

| | C1 | T-B | T-BD | LGBM-TB |
|---|---|---|---|---|
| AUROC true vs false alarm: largest single-channel persistence | 0.853 | 0.806 | 0.778 | 0.792 |
| AUROC: peak score alone | 0.871 | 0.834 | 0.804 | 0.841 |
| AUROC: duration alone | 0.685 | 0.719 | 0.727 | 0.691 |
| Cross-fitted logistic, peak + log duration → + persistence | 0.866 → 0.874 | 0.763 → 0.810 | 0.748 → 0.773 | 0.694 → 0.738 |

Persistence correlates with duration (Spearman 0.36–0.52) and adds 0.01–0.05 AUROC over peak score and duration in a fold-cross-fitted descriptive model. Top-channel stability separates poorly (0.52–0.64).

## 10. Representative and explanatory examples

`figures/examples/` with `figures/examples/index.csv`. Each panel shows the three experts' annotations, the majority reference seizure (grey), smoothed window scores with each fold threshold (dashed), alarm spans and **alarm availability times** (vertical lines), and per-channel scores. No EEG is shown (no restore was approved).

- **Representative (deterministic random, seed 0, T-BD, majority, 1 FA/h):** 2 each of detected short, detected long, missed short, missed long and false alarms (files `representative_*`).
- **Explanatory (deliberately selected to illustrate; not representative of the cohort):** A0 → C1 improvement, C1 → T-BD improvement on a short seizure, a timely short-seizure detection, a long seizure missed by T-BD, a late detection, a seizure missed by all five models, and the highest-scoring T-BD false alarm (files `explanatory_*`; selection rules in the index).

## 11. Comparison with published literature (descriptive, separate from primary results)

Full note: E24 in `EXPERIMENTS.md`. Published-style rows below apply non-causal conventions **retrospectively** and are not achievable performance (`tables/published_style.csv`).

| Published reference | Our primary (causal) | Published-style diagnostic |
|---|---|---|
| Median per-patient per-second AUC: T-BD / LGBM-TB | 0.952 / 0.971 (raw scores) | 0.977 / 0.988 with centred 7-window smoothing (uses future data) |
| Tapani 2019 detector (abstract) | median AUC 0.988 (IQR 0.931–0.998) | — |
| Pooled event sensitivity at the 1 FA/h selection: T-BD / LGBM-TB | 74.8% at 0.938 / 82.1% at 1.018 FD/h | 77.3% at 0.908 / 83.6% at 0.998 with a 23 s collar |

- The often-cited **~86.6% event sensitivity at 1 FD/h is unverified** (not in the abstracts; full texts inaccessible) and is not used as a benchmark.
- The published code labels each 32 s epoch at its start, smooths across future epochs, extends each detection by 23 s and picks a pooled kappa-maximising threshold; whether the paper's validation and training are comparable to ours is unconfirmed. **None of our models is described as equivalent to the published detector.**
- The numerical gap in median per-patient AUC disappears for LGBM-TB when centred smoothing and median patient aggregation are applied; this does not establish that postprocessing explains the whole gap.

## 12. Limitations

- **Single dataset, no external validation**; all 79 patients informed model development and every comparison is retrospective.
- **Cross-fitted, not strictly nested threshold selection:** selection-fold scores come from models trained with the held-out fold's patients, and threshold grids pool all folds.
- **Multiple comparisons:** many models, references and operating points; only E9 and E14 were pre-specified, and neither is multiplicity-corrected.
- **Expert disagreement:** the majority reference counts 2-of-3 seizures that the published reference treats as ambiguous; temporal-model gains concentrate there and in a few patients (16, 41).
- **Small subgroups:** few long seizures (121 of 492 are 120 s or longer), and false alarms concentrated in a quarter of patients.
- **Look-ahead:** 0.75–1.75 s of preprocessing filter look-ahead (bounded in section 7).
- **Training labels** are majority-derived; per-channel training uses a channel spreadsheet that covers only a subset of all-3 seizures.
- **No EEG panels** in the examples, and no 0.25 FA/h cross-fitted operating point.

## 13. Remaining improvement hypotheses: what was ruled out and what remains untested

| Method | Status | Evidence |
|---|---|---|
| Per-channel smoothing before aggregation; adaptive background subtraction | **Not pursued** after negative read-only proxies (not full detector experiments) | Exploratory analyses outside this repository |
| Two-threshold confirmation; LightGBM classifier swap | **Empirically ruled out under the tested conditions** | E19, E23: frozen criteria not met |
| Less temporal integration (smoothing over 3 windows, T-BD-S3) | **Supported post hoc** (light-smoothing experiment, section 16) | Timely short +9.0 at matched 1 FA/h without an overall sensitivity loss; internal evidence only |
| Sequential evidence accumulation (CUSUM-style, leaky integration) | **Untested as a detector.** One motivation is weakened: no missed seizure shows sustained subthreshold evidence (M3 = 0). Another remains: many missed seizures carry strong brief evidence (M1/M2: T-BD 50%, T-B 54%, LGBM-TB 84% of missed seizures, majority, 1 FA/h), although brief threshold crossings also occur 17–31 times per hour in background EEG. Accumulation would also add delay, whereas the light-smoothing results (section 16) favour less temporal integration | Not ruled out; any test would need to show that accumulation separates seizure-related brief evidence from background crossings at equal false alarms |
| Channel-specific temporal consistency / accumulation | **Investigated descriptively only** (section 9): single-channel persistence adds 0.01–0.05 AUROC over peak score and duration for separating true from false alarms. **Untested as a detector** | Weak but non-zero signal |
| Published patient-specific online adaptation | **Not investigated** (method not accessible; E24) | Untested |
| Time-frequency correlation and other missing published features; shorter windows and finer steps | **Untested; future work** (E24) | — |

No method beyond operating-point and postprocessing choice is implemented in this report. Section 14 (relaxed FA/h) and section 16 (lighter smoothing) change only the alarm trade-off, not the classifier.

## 14. EXPLORATORY: additional operating points (0.25–1.75 FA/h)

**Status: exploratory.** These are cross-fitted selections from the unchanged protocol (`modeling.phase1_froc.run_model` / `choose`), computed by `modeling.operating_point_search` from **one reusable threshold sweep per model and reference** (A0 reused its saved sweep). Before anything else, the re-selected 0.5 and 1 FA/h selections reproduced all 100 saved fold selections exactly (`results/operating_points/gate.csv`), and the final evaluation reproduced the saved detections and false alarms (`results/final_evaluation/extended/gate.csv`). Existing operating points and primary tables are unchanged. **T-BD at 1 FA/h remains the pre-specified primary configuration.** All results are causal (no centred smoothing, no collar). Tables: `results/final_evaluation/extended/`; figures: `figures/froc_extended_<protocol>.png`, `figures/tradeoff_<protocol>.png`. Run time 15.7 min (sweeps, 3 workers, peak footprint 0.3 GB per worker) + 3.3 min (evaluation).

**Constraint check.** One configuration reaches 2 FA/h: **LGBM-TB, published, 1.75 FA/h target: 2.106 FA/h (standard and consolidation-free) — EXCEEDS the 2 FA/h constraint** and is excluded from the "best below 2" selections. All others are below 2 FA/h under both counts (consolidation-free equals standard for these single-threshold detectors). Realised rates do not always follow the targets: T-B majority realised 0.428 at the 0.25 target and 0.438 at 0.5; T-BD published realised 1.597 at both the 1.5 and 1.75 targets; LGBM-TB published realised 0.230 at 0.25 but 0.749 at 0.5.

### 14.1 Majority reference (selected models)

| Model, target | Actual FA/h | Sensitivity (95% CI) | Short | Long | Timely | Timely short | Within 15 / 30 / 60 s | Burden (availability) | Latency median | FA duration / alarm burden (s/h) | Patients > 1 / > 2 FA/h |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **T-BD 1 (primary)** | **0.985** | **62.6% (52.4–73.2)** | **45.0%** | 85.5% | **42.3%** | **15.1%** | 3.7 / 11.8 / 43.1% | 51.8% | 44 s | 109 / 464 | 19 / 13 |
| T-BD 1.25 | 1.377 | 67.3% (57.0–76.7) | 49.6% | 90.2% | 43.1% | 15.1% | 4.1 / 13.4 / 44.1% | 55.7% | 43 s | 139 / 531 | 30 / 16 |
| T-BD 1.5 | 1.431 | 68.1% (58.1–77.3) | 51.1% | 90.2% | 46.7% | 20.9% | 4.7 / 15.7 / 47.0% | 57.1% | 40 s | 142 / 539 | 31 / 15 |
| T-BD 1.75 | 1.705 | 72.0% (61.4–80.8) | 55.4% | 93.5% | 43.3% | 17.3% | 5.1 / 13.8 / 44.5% | 60.2% | 42 s | 167 / 609 | 35 / 23 |
| T-B 1.5 | 1.450 | 73.0% (62.6–81.1) | 57.6% | 93.0% | 44.5% | 21.2% | 4.3 / 16.1 / 46.7% | 63.5% | 37 s | 145 / 580 | 31 / 18 |
| T-B 1.75 | 1.577 | 74.2% (64.2–82.6) | 59.0% | 93.9% | 43.1% | 18.3% | 3.9 / 16.5 / 46.5% | 64.2% | 38 s | 163 / 619 | 33 / 19 |
| LGBM-TB 1 | 1.039 | 66.5% (54.1–76.7) | 47.1% | 91.6% | 42.9% | 12.2% | 2.6 / 11.0 / 42.5% | 57.7% | 47 s | 118 / 492 | 27 / 15 |
| LGBM-TB 1.5 | 1.477 | 74.6% (62.9–83.8) | 58.3% | 95.8% | 41.5% | 13.7% | 4.1 / 12.6 / 43.1% | 65.1% | 45 s | 152 / 611 | 36 / 21 |
| LGBM-TB 1.75 | 1.723 | 76.2% (65.2–84.9) | 60.8% | 96.3% | 44.1% | 17.6% | 6.3 / 15.9 / 47.6% | 67.5% | 41 s | 166 / 642 | 37 / 22 |

All 60 operating points (5 models × 2 references × 6 targets), with CIs and patient false-alarm distributions: `extended/operating_points.csv`; exclusions of patients 16 and 41: `extended/robustness.csv`.

**The 75–80% exploratory goal.** Under the majority reference, **LGBM-TB at the 1.75 target reaches 76.2% (CI 65.2–84.9) at 1.723 FA/h**, and LGBM-TB at 1.5 reaches 74.6% at 1.477 FA/h; T-B reaches 74.2% at 1.577 and T-BD 72.0% at 1.705. **Timely sensitivity does not follow**: it stays at 41–47% for every temporal model and operating point, and timely short-seizure sensitivity at 12–21%. The extra detections are mostly not earlier alarms. Of the seizures recovered at the 1.75 target (T-BD 46, T-B 49, LGBM-TB 48), 17 / 16 / 13 receive a timely new alarm, 14 / 15 / 10 are credited only by an alarm already active before onset, and 15 / 18 / 25 receive their first new alarm after the seizure has ended. Of those late ones, 9 / 15 / 19 had smoothed evidence during the seizure but were confirmed late, 6 / 2 / 6 had smoothed evidence that arrived late, and T-B has 1 with raw evidence only after the end (section 16).

### 14.2 Gains relative to 1 FA/h and diminishing returns

| Majority, 1 → 1.75 FA/h target | Δ sensitivity (95% CI) | Gained / lost (net short gained) | Timely net gained | Added false alarms | Net detections per added FA | Δ burden (availability) | Patients net gain / loss; top patient share | Δ without 16 and 41 |
|---|---|---|---|---|---|---|---|---|
| T-BD | +9.3 (+4.8 to +13.7) | 46 / 0 (29) | +5 | 79 | 0.58 | +8.5 | 15 / 0; 28% (41) | +7.0 |
| T-B | +9.1 (+4.9 to +13.5) | 49 / 4 (34) | −7 | 62 | 0.73 | +8.5 | 16 / 0; 22% (14) | +8.9 |
| LGBM-TB | +9.8 (+6.5 to +12.8) | 48 / 0 (38) | +6 | 75 | 0.64 | +9.8 | 14 / 0; 17% (16) | +9.4 |
| C1 | +11.8 (+7.0 to +15.8) | 60 / 2 (39) | 0 | 80 | 0.73 | +11.6 | 18 / 0; 22% (16) | +9.7 |
| A0 | +14.2 (+7.5 to +20.2) | 71 / 1 (46) | +17 | 66 | 1.06 | +7.8 | 19 / 0; 31% (16) | +11.3 |

Published reference, 1 → 1.75: T-BD +4.2 (+1.8 to +6.1), T-B +7.3 (+3.2 to +11.1), LGBM-TB +2.7 (−2.8 to +10.1, and its 1.75 point exceeds 2 FA/h); timely changes −4.5 to +6.4 points. Gains are spread over 14–19 patients under majority with no patient losing net; under published they involve 6–14 patients.

**Marginal efficiency between consecutive targets** (`extended/marginal.csv`; net detections per added false alarm, majority):

| Step | A0 | C1 | T-BD | T-B | LGBM-TB |
|---|---|---|---|---|---|
| 0.25 → 0.5 | 0.79 | 1.24 | 3.37 | 86.0 (FA/h barely rose: 0.428 → 0.438) | 0.73 |
| 0.5 → 1 | 0.70 | 0.71 | 1.60 | 0.90 | 1.83 |
| 1 → 1.25 | 0.66 | 1.58 | 0.53 | 0.96 | 0.52 |
| 1.25 → 1.5 | 0.85 | 0.52 | 0.67 | 0.65 | 1.53 |
| 1.5 → 1.75 | 6.00 (FA/h barely rose: 1.568 → 1.605) | 0.41 | 0.63 | 0.43 | 0.30 |

**Diminishing returns begin at about 1 FA/h for the temporal models**: below it, each added false alarm buys about 1.6–1.8 net detections (T-BD, LGBM-TB, 0.5 → 1); above it, about 0.3–0.7 (one exception: LGBM-TB 1.25 → 1.5, 1.53). **Timely net gains above 1 FA/h are small or negative** (T-BD +4, +18, −17 detections over the three steps; T-B −6, +6, −7; LGBM-TB +1, −8, +13). Under the published reference returns diminish earlier (0–0.50 net detections per added FA above 1 FA/h for T-BD and T-B).

### 14.3 Which 1 FA/h misses are recovered (fixed 1 FA/h categories)

Missed seizures at T-BD/T-B/LGBM-TB 1 FA/h, tracked with their **fixed** 1 FA/h categories (`extended/recovery_fixed_categories.csv`), majority reference:

| Recovered at target | M1 (crossing suppressed by minimum duration) | M2 (brief, unsmoothed only) | M4 | M5 | M6 (no meaningful elevation) |
|---|---|---|---|---|---|
| T-BD 1.25 / 1.5 / 1.75 (of 24 / 76 / 12 / 2 / 70) | 15 / 15 / 18 | 7 / 12 / 24 | 0 / 0 / 1 | 1 / 0 / 2 | 0 / 0 / 1 |
| T-B 1.25 / 1.5 / 1.75 (of 24 / 79 / 13 / 1 / 55) | 15 / 19 / 19 | 9 / 21 / 25 | 1 / 2 / 2 | 0 / 0 / 0 | 2 / 2 / 3 |
| LGBM-TB 1.25 / 1.5 / 1.75 (of 39 / 99 / 3 / 2 / 22) | 18 / 29 / 32 | 3 / 10 / 14 | 0 / 0 / 0 | 0 / 1 / 2 | 0 / 0 / 0 |

At 1.75 FA/h: T-BD recovers 46 (17 before seizure end; 2 / 4 / 18 within 15 / 30 / 60 s) for 79 added false alarms and no losses; T-B 49 (16 timely; 3 / 11 / 27) for 62 added false alarms and 4 losses; LGBM-TB 48 (13 timely; 6 / 12 / 34) for 75 added false alarms and no losses. **Relaxing the constraint preferentially recovers M1 seizures** (75–82% at 1.75), recovers a minority of M2 seizures (LGBM-TB 14%, T-BD 32%, T-B 32%) despite LGBM-TB's large M2 group, and essentially never recovers M6. LGBM-TB's high M1/M2 share therefore did not translate into a disproportionate response: its gain (+9.8 points) is similar to T-BD's and T-B's.

### 14.4 Best observed configurations below 2 FA/h (exploratory model selection)

| Reference | Metric | Best (actual FA/h) | Value (95% CI) |
|---|---|---|---|
| Majority | Overall sensitivity | LGBM-TB 1.75 (1.723) | 76.2% (65.2–84.9) |
| Majority | Short-seizure sensitivity | LGBM-TB 1.75 (1.723) | 60.8% (37.8–75.0) |
| Majority | Timely sensitivity | T-BD 1.5 (1.431) | 46.7% (37.1–57.9) |
| Majority | Timely short-seizure sensitivity | T-B 1.5 (1.450) | 21.2% (13.0–29.9) |
| Majority | Seizure-burden coverage (availability) | LGBM-TB 1.75 (1.723) | 67.5% (59.1–74.4) |
| Published | Overall sensitivity | T-B 1.75 (1.717) | 86.7% (77.8–93.0) |
| Published | Short-seizure sensitivity | T-B 1.75 (1.717) | 73.2% (57.4–84.5) |
| Published | Timely sensitivity | LGBM-TB 0.5 (0.749) | 60.0% (43.3–75.3) |
| Published | Timely short-seizure sensitivity | LGBM-TB 1.5 (1.867) | 31.2% (21.1–48.1) |
| Published | Seizure-burden coverage (availability) | T-B 1.75 (1.717) | 76.5% (70.5–82.1) |

**Strongest observed trade-off (exploratory, not validated):** no single configuration leads on every axis. For overall and short-seizure sensitivity under 2 FA/h, **LGBM-TB at the 1.5–1.75 targets** (74.6–76.2% majority at 1.48–1.72 FA/h) and **T-B at 1.5–1.75** (published 84.8–86.7% at 1.33–1.72) lead; for timeliness, no relaxed point is clearly better than 1 FA/h, and the highest timely values occur at different, lower-FA points (published LGBM-TB 0.5). From 1 FA/h to the 1.75 target the improvements cost roughly **1.4–1.7 added false alarms per net extra seizure detected** (T-BD 79/46 = 1.72, T-B 62/45 = 1.38, LGBM-TB 75/48 = 1.56; equivalently 0.58–0.73 net detections per added false alarm, the unit of the section 14.2 tables) and add 10–16 patients above 1 FA/h (temporal models, majority). Confidence intervals of neighbouring configurations overlap widely.

## 15. Consolidated numerical summary

| | T-BD 1 FA/h (primary) | T-B 1 FA/h | LGBM-TB 1 FA/h | LGBM-TB 1.75 FA/h target (exploratory) |
|---|---|---|---|---|
| Discrimination: mean fold window AUROC / median per-patient per-second AUC (published, raw causal) | 0.921 / 0.952 | 0.921 / 0.961 | 0.929 / 0.971 | same model |
| Majority: actual FA/h | 0.985 | 1.012 | 1.039 | 1.723 |
| Majority: sensitivity / short / long | 62.6 / 45.0 / 85.5% | 65.0 / 46.8 / 88.8% | 66.5 / 47.1 / 91.6% | 76.2 / 60.8 / 96.3% |
| Majority: timely / timely short | 42.3 / 15.1% | 44.5 / 17.6% | 42.9 / 12.2% | 44.1 / 17.6% |
| Majority: seizure burden (availability) | 51.8% | 55.6% | 57.7% | 67.5% |
| Majority: latency median (IQR) | 44 s (32–57) | 40 s (31–55) | 47 s (35–58) | 41 s |
| Majority: false-alarm duration / alarm burden (s per h) | 109 / 464 | 111 / 478 | 118 / 492 | 166 / 642 |
| Majority: patients > 1 FA/h (of 79) | 19 | 21 | 27 | 37 |
| Published: sensitivity at actual FA/h | 74.8% at 0.938 | 79.4% at 0.948 | 82.1% at 1.018 | 84.8% at 2.106 (exceeds 2 FA/h) |
| Published: timely / seizure burden (availability) | 49.4 / 64.0% | 48.8 / 67.5% | 47.6 / 70.2% | 53.9 / 73.7% |

**Reading the summary.** Relaxing the false-alarm constraint to about 1.5–1.75 FA/h raises standard event sensitivity by about 8–10 points (majority) for every temporal model, with gains spread across patients and robust to excluding patients 16 and 41, but at diminishing returns (about 0.6 net detections per added false alarm, i.e. about 1.4–1.7 added false alarms per net extra seizure) and **without a corresponding gain in timely detection**. Seizure-burden coverage counted only from the moment each alarm becomes available (a real-time quantity, no retrospective credit) does rise, by +8.5 to +9.8 points from 1 to 1.75 FA/h (section 14.2). A relaxed point therefore helps real-time burden monitoring as well as retrospective marking. What it does not improve is the share of seizures announced by a new alarm before they end. For real-time alarming, the evidence therefore does not favour a relaxed operating point over 1 FA/h. Section 16 shows that lighter smoothing improves timely detection more than relaxing the false-alarm rate does.

@@S3@@
