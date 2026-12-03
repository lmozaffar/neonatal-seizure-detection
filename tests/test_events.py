import numpy as np
import pandas as pd
import pytest

from modeling.events import (BASELINE, COUNT_COLUMNS, PostProcessing, build_timeline, consensus_seconds,
                             evaluate_model, fold_counts, lofo_thresholds, match, postprocess_experiment,
                             postprocess_grid, reference_events, score_timeline, smooth_scores, summarize)


def _ann(n_seconds, **marks):
    """(3, n) zeros; marks like A=[(10, 20)] set [10, 20) to 1 for expert A."""
    ann = np.zeros((3, n_seconds))
    for e, spans in marks.items():
        for a, b in spans:
            ann["ABC".index(e), a:b] = 1
    return ann


def _pred(scores, subject_id=1, fold=0, eligible=True):
    """12 s windows every 6 s. Window k scores seconds [6k + 6, 6k + 12) (window 0: [0, 12))."""
    start = np.arange(len(scores)) * 6.0
    return pd.DataFrame({"subject_id": subject_id, "start_s": start, "end_s": start + 12.0, "label": 0,
                         "eligible": eligible, "score": np.asarray(scores, float), "fold": fold})


def _evaluate(scores, ann, threshold=0.5, eligible=True):
    tl, events = build_timeline(_pred(scores, eligible=eligible), {1: ann})
    return summarize(tl, events, match(tl, threshold, len(events))), events


# ---- reference events -------------------------------------------------------------

def test_consensus_events_need_two_experts_and_keep_short_events():
    # A+B agree on [12, 20) and [40, 43); A alone on [10, 12); C alone on [30, 35).
    ann = _ann(60, A=[(10, 20), (40, 43)], B=[(12, 20), (40, 43)], C=[(30, 35)])
    annotated, consensus, any_expert = consensus_seconds(ann)
    ev = reference_events(1, consensus)
    assert ev.start_s.tolist() == [12, 40] and ev.end_s.tolist() == [20, 43]
    assert ev.duration_s.tolist() == [8, 3]                                   # 3 s event kept
    assert any_expert[10:12].all() and any_expert[30:35].all() and not consensus[30:35].any()


def test_one_second_break_makes_two_events():
    ann = _ann(30, A=[(10, 15), (16, 20)], B=[(10, 15), (16, 20)])
    ev = reference_events(1, consensus_seconds(ann)[1])
    assert list(zip(ev.start_s, ev.end_s)) == [(10, 15), (16, 20)]


def test_unannotated_seconds_are_neither_events_nor_evaluable():
    ann = _ann(30, A=[(0, 10)], B=[(0, 10)])
    ann[2, 5] = np.nan                                  # C has no value for second 5
    ann[:, 24:] = np.nan                                # recording annotation ends at 24 s
    tl, events = build_timeline(_pred([0, 0, 0, 0]), {1: ann})   # windows reach 30 s
    assert list(zip(events.start_s, events.end_s)) == [(0, 5), (6, 10)]
    assert not tl.evaluable[5] and not tl.evaluable[24:30].any() and tl.evaluable[:5].all()


# ---- score timeline ---------------------------------------------------------------

def test_each_second_takes_the_earliest_ending_window():
    score, decision = score_timeline(_pred([0.1, 0.2, 0.3]), 24)
    assert (score[:12] == 0.1).all() and (decision[:12] == 12).all()
    assert (score[12:18] == 0.2).all() and (decision[12:18] == 18).all()
    assert (score[18:24] == 0.3).all() and (decision[18:24] == 24).all()


def test_ineligible_windows_are_dropped():
    score, decision = score_timeline(_pred([0.1, 0.2, 0.3], eligible=[True, False, True]), 24)
    assert (score[12:18] == 0.3).all() and (decision[12:18] == 24).all()     # next eligible window, later decision
    score, _ = score_timeline(_pred([0.1, 0.2, 0.3], eligible=[False, False, True]), 24)
    assert np.isnan(score[:12]).all() and (score[12:] == 0.3).all()


def test_scores_are_not_rescaled():
    # SVC margins: negative scores and a threshold of 0 work like probabilities and 0.5.
    s, _ = _evaluate([-2.0, -1.0, 0.0, -0.5], _ann(30), threshold=0.0)
    assert s["n_detections"] == 1


# ---- thresholding and false alarms ------------------------------------------------

def test_threshold_is_inclusive_and_adjacent_seconds_form_one_detection():
    scores = [0, 0.5, 0.5, 0, 0.7, 0]                   # windows 1-2 -> [12, 24), window 4 -> [30, 36)
    s, _ = _evaluate(scores, _ann(42), threshold=0.5)
    assert s["n_detections"] == 2 and s["n_false_alarms"] == 2
    assert s["hours"] == pytest.approx(42 / 3600)
    assert s["fa_per_h"] == pytest.approx(2 / (42 / 3600))
    assert _evaluate(scores, _ann(42), threshold=0.51)[0]["n_detections"] == 1


def test_false_alarm_on_ambiguous_time_is_lenient_only():
    scores = np.zeros(9)
    scores[7] = 1                                      # window 7 -> [48, 54)
    s, _ = _evaluate(scores, _ann(60, C=[(50, 52)]))   # C alone: ambiguous, not an event
    assert s["n_events"] == 0 and s["n_false_alarms"] == 1 and s["n_false_alarms_lenient"] == 0


def test_detections_do_not_cross_subjects():
    pred = pd.concat([_pred([1, 1], subject_id=1), _pred([1, 1], subject_id=2)])
    tl, events = build_timeline(pred, {1: _ann(18), 2: _ann(18)})
    assert summarize(tl, events, match(tl, 0.5, len(events)))["n_detections"] == 2


# ---- matching and latency ---------------------------------------------------------

def test_detection_overlapping_an_event_and_its_latency():
    ann = _ann(60, A=[(24, 33)], B=[(24, 33)])
    scores = np.zeros(9)
    scores[4] = 1                                      # window 4 -> [30, 36), decided at 36 s
    s, _ = _evaluate(scores, ann)
    assert (s["n_events"], s["n_detected"], s["n_false_alarms"]) == (1, 1, 0)
    assert s["latency_median_s"] == 36 - 24
    scores[3] = 1                                      # window 3 -> [24, 30), decided at 30 s
    assert _evaluate(scores, ann)[0]["latency_median_s"] == 30 - 24


def test_missed_event():
    s, _ = _evaluate(np.zeros(9), _ann(60, A=[(24, 33)], B=[(24, 33)]))
    assert (s["n_events"], s["n_detected"], s["n_missed"], s["sensitivity"]) == (1, 0, 1, 0)


def test_alarm_before_onset_counts_as_zero_latency():
    scores = np.zeros(9)
    scores[2:4] = 1                                    # [18, 30), first decision at 24 s
    s, _ = _evaluate(scores, _ann(60, A=[(26, 33)], B=[(26, 33)]))
    assert s["n_detected"] == 1 and s["latency_median_s"] == 0


def test_one_detection_over_two_events_is_counted_as_bridging():
    scores = np.zeros(9)
    scores[3:5] = 1                                    # [24, 36)
    s, _ = _evaluate(scores, _ann(60, A=[(24, 28), (30, 33)], B=[(24, 28), (30, 33)]))
    assert (s["n_events"], s["n_detected"], s["n_detections"], s["n_bridging"]) == (2, 2, 1, 1)
    assert s["n_false_alarms"] == 0


# ---- gaps -------------------------------------------------------------------------

def test_gap_splits_detections_and_hides_events():
    eligible = np.ones(9, bool)
    eligible[3:5] = False                              # seconds [24, 30) have no eligible window
    scores = np.zeros(9)
    scores[[2, 5]] = 1                                 # [18, 24) and [30, 42)
    s, events = _evaluate(scores, _ann(60, A=[(25, 29)], B=[(25, 29)]), eligible=eligible)
    assert events.evaluable_s.tolist() == [0]
    assert (s["n_events"], s["n_events_unevaluable"]) == (0, 1)
    assert s["n_detections"] == 2
    assert s["hours"] == pytest.approx(54 / 3600)


# ---- thresholds chosen on other folds ---------------------------------------------

def _fold_curves(false_alarms):
    """{fold: {threshold: false alarms}} -> fold curve rows, 1 h and 10 events per fold."""
    rows = [{"fold": fold, "threshold": t, "n_false_alarms": fa, "n_detected": 10 if t < 0.5 else 5}
            for fold, by_threshold in false_alarms.items() for t, fa in by_threshold.items()]
    return pd.DataFrame(rows).assign(hours=1.0, n_events=10, n_events_unevaluable=0, n_missed=0, n_detections=0,
                                     n_false_alarms_lenient=0, n_bridging=0, background_s=100,
                                     flagged_background_s=0)


def test_lofo_threshold_ignores_the_test_fold():
    curves = _fold_curves({0: {0.1: 0, 0.5: 0}, 1: {0.1: 5, 0.5: 0}, 2: {0.1: 1, 0.5: 0}})
    assert lofo_thresholds(curves, 1.0) == {0: 0.5, 1: 0.1, 2: 0.5}
    assert lofo_thresholds(curves, -1.0) == {0: np.inf, 1: np.inf, 2: np.inf}


def test_lofo_threshold_stops_at_the_first_excess():
    # At 0.1 whole recordings are one detection: few false alarms and full sensitivity,
    # but 0.3 already exceeds the target, so the scan from the top stops at 0.5.
    curves = _fold_curves({f: {0.1: 0, 0.3: 9, 0.5: 0} for f in range(3)})
    assert lofo_thresholds(curves, 1.0) == {0: 0.5, 1: 0.5, 2: 0.5}


def test_background_flagged_fraction():
    scores = np.zeros(9)
    scores[[4, 7]] = 1                                 # [30, 36) in the event, [48, 54) background
    s, _ = _evaluate(scores, _ann(60, A=[(24, 33)], B=[(24, 33)], C=[(40, 42)]))
    assert s["background_s"] == 60 - 9 - 2             # minus consensus and ambiguous seconds
    assert s["flagged_background_s"] == 3 + 6          # [33, 36) and [48, 54)
    assert s["background_flagged_frac"] == pytest.approx(9 / 49)


def test_fold_curves_add_up_to_all_patients():
    ann = _ann(60, A=[(24, 33)], B=[(24, 33)])
    rng = np.random.default_rng(0)
    pred = pd.concat([_pred(rng.random(9), subject_id=s, fold=s % 2) for s in range(1, 5)])
    tl, events = build_timeline(pred, {s: ann for s in range(1, 5)})
    curves, points, patients = evaluate_model(tl, events, 0.5, fa_targets=(100.0,))
    summed = curves[curves.fold != "all"].groupby("threshold")[COUNT_COLUMNS].sum()
    pooled = curves[curves.fold == "all"].set_index("threshold")[COUNT_COLUMNS]
    pd.testing.assert_frame_equal(summed, pooled, check_dtype=False)
    default = patients[patients.operating_point == "default"]
    assert default.n_false_alarms.sum() == points[(points.operating_point == "default")
                                                  & (points.fold == "all")].n_false_alarms.iloc[0]


# ---- postprocessing: smoothing ----------------------------------------------------

def _post(scores, ann, threshold=0.5, min_duration_s=0, merge_gap_s=0, eligible=True):
    tl, events = build_timeline(_pred(scores, eligible=eligible), {1: ann})
    m = match(tl, threshold, len(events), min_duration_s, merge_gap_s)
    return summarize(tl, events, m), m


def test_smoothing_is_a_causal_moving_average():
    out = smooth_scores(_pred([0, 3, 6, 9]), 3)
    assert out.score.tolist() == [0, 1.5, 3, 6]                # fewer windows at the start
    changed = smooth_scores(_pred([0, 3, 6, 100]), 3)          # a later score changes nothing earlier
    assert changed.score.tolist()[:3] == [0, 1.5, 3]
    assert smooth_scores(_pred([0, 3, 6, 9]), 1).score.tolist() == [0, 3, 6, 9]


def test_smoothing_skips_ineligible_windows_and_subjects():
    out = smooth_scores(_pred([1, 100, 3], eligible=[True, False, True]), 2)
    assert out.score.tolist() == [1, 100, 3]                   # window 2: mean of eligible {3}; window 1 untouched
    pred = pd.concat([_pred([10, 10], subject_id=1), _pred([0, 0], subject_id=2)])
    assert smooth_scores(pred, 3).score.tolist() == [10, 10, 0, 0]


def test_smoothing_keeps_decision_times():
    raw, _ = build_timeline(_pred([0, 1, 0, 1, 0]), {1: _ann(36)})
    smoothed, _ = build_timeline(smooth_scores(_pred([0, 1, 0, 1, 0]), 3), {1: _ann(36)})
    np.testing.assert_array_equal(raw.decision_s, smoothed.decision_s)


def test_smoothing_rejects_missing_windows():
    with pytest.raises(ValueError):
        smooth_scores(_pred([0, 1, 2]).drop(index=1), 2)


# ---- postprocessing: minimum duration ---------------------------------------------

def test_min_duration_delays_the_alarm_and_drops_short_runs():
    ann = _ann(60, A=[(24, 48)], B=[(24, 48)])
    scores = np.zeros(9)
    scores[3:6] = 1                                    # [24, 42): 18 s, decided at 30, 36, 42
    latency = {d: _post(scores, ann, min_duration_s=d)[0]["latency_median_s"] for d in (0, 12, 18)}
    assert latency == {0: 30 - 24, 12: 36 - 24, 18: 42 - 24}   # alarm when the D-th second is decided
    s, _ = _post(scores, ann, min_duration_s=24)
    assert (s["n_detected"], s["n_detections"]) == (0, 0)


def test_min_duration_removes_short_false_alarms_and_their_flagged_time():
    scores = np.zeros(9)
    scores[7] = 1                                      # 6 s blip [48, 54)
    assert _post(scores, _ann(60))[0]["n_false_alarms"] == 1
    s, _ = _post(scores, _ann(60), min_duration_s=12)
    assert (s["n_false_alarms"], s["flagged_background_s"]) == (0, 0)


# ---- postprocessing: merging ------------------------------------------------------

def test_merge_joins_runs_within_the_gap_without_filling_it():
    scores = np.zeros(9)
    scores[[1, 3]] = 1                                 # [12, 18) and [24, 30): 6 s apart
    s0, _ = _post(scores, _ann(60))
    s6, m6 = _post(scores, _ann(60), merge_gap_s=6)
    assert (s0["n_detections"], s6["n_detections"]) == (2, 1)
    assert m6["det_alarm_s"].tolist() == [18]          # the first run's alarm
    assert s0["flagged_background_s"] == s6["flagged_background_s"] == 12


def test_event_inside_a_merge_gap_is_not_detected():
    scores = np.zeros(9)
    scores[[1, 3]] = 1                                 # flagged [12, 18) and [24, 30)
    s, _ = _post(scores, _ann(60, A=[(19, 23)], B=[(19, 23)]), merge_gap_s=6)
    assert (s["n_events"], s["n_detected"], s["n_false_alarms"]) == (1, 0, 1)


def test_false_alarm_merged_into_a_seizure_detection():
    ann = _ann(60, A=[(30, 36)], B=[(30, 36)])
    scores = np.zeros(9)
    scores[[1, 4]] = 1                                 # [12, 18) alarm at 18, then [30, 36) alarm at 36
    s, _ = _post(scores, ann, merge_gap_s=6)           # 12 s apart: not merged
    assert (s["n_false_alarms"], s["latency_median_s"]) == (1, 6)
    s, _ = _post(scores, ann, merge_gap_s=12)          # merged: alarm at 18 is still active at onset
    assert (s["n_false_alarms"], s["n_detected"], s["latency_median_s"]) == (0, 1, 0)


def test_merge_does_not_cross_subjects():
    pred = pd.concat([_pred([0, 0, 1], subject_id=1), _pred([1, 0, 0], subject_id=2)])
    tl, events = build_timeline(pred, {1: _ann(24), 2: _ann(24)})
    assert len(match(tl, 0.5, len(events), merge_gap_s=30)["det_start"]) == 2


# ---- causal timing ----------------------------------------------------------------

@pytest.mark.parametrize("seed", range(5))
def test_alarms_before_t_do_not_depend_on_later_windows(seed):
    rng = np.random.default_rng(seed)
    scores = rng.random(40)
    ann = _ann(250, A=[(60, 120)], B=[(60, 120)])
    cfg = PostProcessing(smooth=3, min_duration_s=12, merge_gap_s=12)

    def alarms(pred):
        tl, events = build_timeline(smooth_scores(pred, cfg.smooth), {1: ann})
        return match(tl, 0.6, len(events), cfg.min_duration_s, cfg.merge_gap_s)["det_alarm_s"]

    full = _pred(scores)
    for cut in (60, 120, 180):                         # keep only windows that have ended by `cut`
        early = alarms(full[full.end_s <= cut])
        assert early[early <= cut].tolist() == [a for a in alarms(full) if a <= cut]


# ---- fold counts and the selection protocol ---------------------------------------

def test_fold_counts_equal_summarize_per_fold():
    ann = _ann(60, A=[(24, 40)], B=[(24, 40)], C=[(50, 52)])
    rng = np.random.default_rng(1)
    pred = pd.concat([_pred(rng.random(9), subject_id=s, fold=s % 3) for s in range(1, 7)])
    tl, events = build_timeline(pred, {s: ann for s in range(1, 7)})
    m = match(tl, 0.4, len(events), min_duration_s=12, merge_gap_s=6)
    counts = fold_counts(tl, events, m)
    for fold in range(3):
        sub = tl.subset(tl.fold == fold)
        s = summarize(sub, events, match(sub, 0.4, len(events), 12, 6))
        assert counts.loc[fold].to_dict() == pytest.approx({c: s[c] for c in COUNT_COLUMNS})


def _toy_cohort(seed=0, n_subjects=9, n_windows=30):
    rng = np.random.default_rng(seed)
    preds, anns = [], {}
    for s in range(1, n_subjects + 1):
        onset = 6 * rng.integers(5, 20)
        anns[s] = _ann(6 * n_windows + 6, A=[(onset, onset + 40)], B=[(onset, onset + 40)])
        scores = rng.random(n_windows) * 0.6
        scores[onset // 6: onset // 6 + 6] += 0.4      # seizure windows score higher
        preds.append(_pred(scores, subject_id=s, fold=s % 3))
    return pd.concat(preds), anns


def test_postprocess_choice_ignores_the_test_folds_labels():
    pred, anns = _toy_cohort()
    configs = postprocess_grid((1, 3), (0, 12), (0, 12))
    _, configs_df, selected, comparison = postprocess_experiment(pred, anns, configs, fa_targets=(20.0,))
    assert len(configs_df) == len(configs) and set(comparison.method) == {"baseline", "postprocessed"}
    moved = {s: (np.roll(a, 60, axis=1) if s % 3 == 0 else a) for s, a in anns.items()}   # change fold 0's labels
    _, _, selected_moved, _ = postprocess_experiment(pred, moved, configs, fa_targets=(20.0,))
    cols = ["config", "threshold"]
    pd.testing.assert_frame_equal(selected[selected.fold == 0][cols].reset_index(drop=True),
                                  selected_moved[selected_moved.fold == 0][cols].reset_index(drop=True))


def test_postprocess_baseline_matches_plain_lofo():
    pred, anns = _toy_cohort(seed=2)
    _, configs_df, _, comparison = postprocess_experiment(pred, anns, [BASELINE, PostProcessing(3, 0, 0)],
                                                          fa_targets=(20.0,))
    base = comparison[comparison.method == "baseline"].iloc[0]
    tl, events = build_timeline(pred, anns)
    _, points, _ = evaluate_model(tl, events, 0.5, fa_targets=(20.0,))
    lofo = points[(points.operating_point == "lofo_fa20") & (points.fold == "all")].iloc[0]
    assert (base.n_detected, base.n_false_alarms) == (lofo.n_detected, lofo.n_false_alarms)
