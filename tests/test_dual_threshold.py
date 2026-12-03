import numpy as np
import pandas as pd
import pytest

from modeling.dual_threshold import (D2_VALUES, DualRule, candidate_grids, choose_rule, dual_match, paired_bootstrap,
                                     select_fold)
from modeling.events import PostProcessing, match, runs, smooth_scores
from modeling.phase1_froc import protocol_timelines
from modeling.protocols import MAJORITY


def _ann(n_seconds, **marks):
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


def _timelines(pred, ann, smoothings):
    return protocol_timelines(pred, {1: ann} if not isinstance(ann, dict) else ann, MAJORITY, smoothings)


# ---- reference arm ----------------------------------------------------------------

@pytest.mark.parametrize("cfg", [PostProcessing(), PostProcessing(1, 18, 0), PostProcessing(3, 12, 30),
                                 PostProcessing(5, 24, 6)])
def test_no_raw_path_reproduces_events_match(cfg):
    rng = np.random.default_rng(0)
    scores = rng.random(60)
    ann = _ann(372, A=[(60, 120), (250, 262)], B=[(60, 120), (250, 262)], C=[(200, 210)])
    timelines, events = _timelines(_pred(scores), ann, {1, cfg.smooth})
    tl = timelines[cfg.smooth]
    for t1 in (0.4, 0.6, 0.8):
        ref = match(tl, t1, len(events), cfg.min_duration_s, cfg.merge_gap_s)
        got = dual_match(tl, timelines[1], DualRule(cfg, t1), len(events))
        for key in ref:
            np.testing.assert_array_equal(ref[key], got[key], err_msg=f"{key} at t1={t1}")


# ---- raw path and D2 --------------------------------------------------------------

def test_single_high_window_bypasses_the_smoothed_min_duration():
    scores = np.full(30, 0.1)
    scores[10] = 0.95                         # window 10 scores [66, 72) and ends at 72
    ann = _ann(186, A=[(66, 72)], B=[(66, 72)])
    timelines, events = _timelines(_pred(scores), ann, {1})
    cfg = PostProcessing(1, 24, 30)
    assert not dual_match(timelines[1], timelines[1], DualRule(cfg, 0.5), len(events))["event_detected"][0]
    m = dual_match(timelines[1], timelines[1], DualRule(cfg, 0.5, t2=0.9, d2=0), len(events))
    assert m["event_detected"][0] and m["det_alarm_s"].tolist() == [72.0]


@pytest.mark.parametrize("d2, n_windows, gap, expected_alarms", [
    (0, 1, False, [72.0]),       # one window: alarm at its end
    (6, 1, False, [72.0]),       # 6 flagged seconds = one full window, same alarm
    (12, 1, False, []),          # needs two consecutive windows
    (12, 2, False, [78.0]),      # two windows: alarm one window later
    (0, 1, True, [72.0]),        # a gap leaves 3 flagged seconds: D2 = 0 still alarms
    (6, 1, True, []),            # ... but they are fewer than 6, so D2 = 6 does not
])
def test_d2_semantics(d2, n_windows, gap, expected_alarms):
    scores = np.full(30, 0.1)
    scores[10:10 + n_windows] = 0.95          # window 10 scores [66, 72), window 11 [72, 78)
    ann = _ann(186)
    if gap:
        ann[2, 69:72] = np.nan                # expert C has no value: seconds 69-71 not evaluable
    timelines, events = _timelines(_pred(scores), ann, {1})
    m = dual_match(timelines[1], timelines[1], DualRule(PostProcessing(1, 24, 0), 2.0, t2=0.9, d2=d2), len(events))
    assert m["det_alarm_s"].tolist() == expected_alarms
    assert set(D2_VALUES) == {0, 6, 12}


# ---- alarm-time causality ---------------------------------------------------------

def _first_known(pred, ann, rule: DualRule, n_seconds):
    """Oracle: for every second, the earliest window end T at which it is flagged using only windows
    that have ended by T (smoothed and raw paths recomputed from scratch on the truncated data)."""
    first = np.full(n_seconds + 1, np.inf)
    for T in np.sort(pred.end_s.unique()):
        trunc = pred[pred.end_s <= T]
        timelines, _ = _timelines(trunc, ann, {1, rule.cfg.smooth})
        s, r = timelines[rule.cfg.smooth], timelines[1]
        flagged = np.zeros(len(s.score), bool)
        for tl, thr, need in [(s, rule.t1, max(rule.cfg.min_duration_s, 1)), (r, rule.t2, max(rule.d2, 1))]:
            for a, b in zip(*runs(tl.evaluable & (tl.score >= thr))):
                if b - a >= need:
                    flagged[a:b] = True
        flagged = np.r_[flagged, np.zeros(len(first) - len(flagged), bool)][:len(first)]
        first = np.where(flagged & ~np.isfinite(first), T, first)
    return first


def test_combined_alarms_never_precede_the_evidence_overlap_and_merge():
    scores = np.full(42, 0.1)
    scores[10:16] = 0.6       # smoothed (k=3) >= 0.5 on windows 12-15: [78, 102), reaches 18 s at second 95 (t=96)
    scores[13] = 0.95         # raw window 13 inside that run: [84, 90), known at 90 -> earlier alarm (overlap)
    scores[20] = 0.95         # raw window 20: [126, 132), 24 s after the run -> joined by the 30 s merge gap
    scores[33] = 0.95         # raw window 33: [204, 210), far away -> its own detection
    n = 42 * 6 + 6
    ann = _ann(n, A=[(80, 100), (204, 210)], B=[(80, 100), (204, 210)])
    pred = _pred(scores)
    rule = DualRule(PostProcessing(3, 18, 30), t1=0.5, t2=0.9, d2=0)
    timelines, events = _timelines(pred, ann, {1, 3})
    m = dual_match(timelines[3], timelines[1], rule, len(events))
    oracle = _first_known(pred, ann, rule, n)
    expected = [oracle[a:b][np.isfinite(oracle[a:b])].min() for a, b in zip(m["det_start"], m["det_end"])]
    assert m["det_alarm_s"].tolist() == expected == [90.0, 210.0]
    # the joined raw run is part of the first detection, whose alarm stays the earliest evidence
    assert m["det_start"][0] == 78 and m["det_end"][0] == 132
    # and no flagged second is ever alarmed before it could be known
    on = np.flatnonzero(m["on"])
    det_of = np.searchsorted(m["det_start"], on, side="right") - 1
    assert np.all(m["det_alarm_s"][det_of] >= oracle[on].min())
    # without the raw path the same run alarms only when it has lasted 18 s
    ref = dual_match(timelines[3], timelines[1], DualRule(rule.cfg, 0.5), len(events))
    assert ref["det_alarm_s"].tolist() == [96.0]


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_combined_alarms_match_the_online_oracle_on_random_scores(seed):
    rng = np.random.default_rng(seed)
    scores = rng.random(40) ** 3
    n = 40 * 6 + 6
    ann = _ann(n)
    ann[0, 100:104] = np.nan                  # a non-evaluable stretch
    pred = _pred(scores)
    for rule in [DualRule(PostProcessing(3, 12, 30), 0.3, 0.8, 0), DualRule(PostProcessing(5, 18, 12), 0.25, 0.7, 12),
                 DualRule(PostProcessing(1, 24, 6), 0.5, 0.85, 6)]:
        timelines, events = _timelines(pred, ann, {1, rule.cfg.smooth})
        m = dual_match(timelines[rule.cfg.smooth], timelines[1], rule, len(events))
        oracle = _first_known(pred, ann, rule, n)
        for a, b, alarm in zip(m["det_start"], m["det_end"], m["det_alarm_s"]):
            assert alarm == oracle[a:b][np.isfinite(oracle[a:b])].min()


# ---- candidates and choice use the other folds only -------------------------------

def _folds():
    rng = np.random.default_rng(4)
    preds, anns = [], {}
    for sid in range(1, 7):
        s = rng.random(40) * 0.5
        s[9:14] += 0.5
        preds.append(_pred(s, sid, fold=(sid - 1) % 3))
        anns[sid] = _ann(246, A=[(60, 90)], B=[(60, 90)], C=[(60, 90)])
    return pd.concat(preds, ignore_index=True), anns


def test_grids_ignore_the_held_out_fold():
    pred, _ = _folds()
    changed = pred.copy()
    changed.loc[changed.fold == 0, "score"] = 5.0 + np.arange((changed.fold == 0).sum())   # far above the rest
    a = candidate_grids(pred, smooth_scores(pred, 3), 0, 0.5)
    b = candidate_grids(changed, smooth_scores(changed, 3), 0, 0.5)
    for x, y in zip(a, b):
        np.testing.assert_array_equal(x, y)
    assert np.isinf(a[1][-1]) and a[0][0] == 0.5 and np.all(a[0] >= 0.5)


def test_choice_ignores_the_held_out_fold():
    pred, anns = _folds()
    cfg = PostProcessing(3, 12, 30)
    changed = pred.copy()
    hit = changed.fold == 0
    changed.loc[hit, "score"] = np.random.default_rng(9).random(hit.sum())        # fold 0 scores replaced
    rules = []
    for p in (pred, changed):
        timelines, events = protocol_timelines(p, anns, MAJORITY, {1, 3})
        rule, _, cand = select_fold(timelines, p, events, 0, cfg, 0.55, MAJORITY, 1000.0)
        rules.append(rule)
        assert (cand.fold == 0).all()
    assert rules[0] == rules[1]


def test_ties_prefer_lower_fa_then_higher_t2_t1_and_d2():
    cfg = PostProcessing(3, 18, 30)
    cand = pd.DataFrame({"t1": [0.5, 0.5, 0.6, 0.6, 0.6, 0.7],
                         "t2": [np.inf, 0.9, 0.9, 0.95, 0.95, 0.95],
                         "d2": [0, 0, 0, 0, 12, 6],
                         "sensitivity": [0.30, 0.40, 0.40, 0.40, 0.40, 0.50],
                         "fa_per_h_protocol": [0.5, 0.9, 0.8, 0.8, 0.8, 1.2]})
    rule, _ = choose_rule(cand, cfg, 1.0)                     # 0.50 is infeasible (1.2 FA/h)
    assert rule == DualRule(cfg, 0.6, 0.95, 12)
    rule, _ = choose_rule(cand.iloc[:2], cfg, 0.6)            # only the reference is feasible
    assert rule == DualRule(cfg, 0.5, np.inf, 0)


# ---- paired bootstrap -------------------------------------------------------------

def test_paired_bootstrap_is_deterministic_and_resamples_whole_patients():
    pat = lambda det, det_s: pd.DataFrame({"subject_id": [1, 2], "n_events": [10, 10], "n_detected": det,
                                           "n_events_short": [5, 5], "n_detected_short": det_s,
                                           "n_false_alarms_protocol": [1, 1], "hours_protocol": [1.0, 1.0]})
    ev = lambda lat: pd.DataFrame({"event_row": [0, 1], "subject_id": [1, 2], "detected": [True, True],
                                   "latency_s": lat})
    ref, dual = pat([5, 5], [0, 0]), pat([5, 5], [5, 0])
    a = paired_bootstrap(ref, dual, ev([10.0, 10.0]), ev([4.0, 10.0]), n_boot=400, seed=0)
    b = paired_bootstrap(ref, dual, ev([10.0, 10.0]), ev([4.0, 10.0]), n_boot=400, seed=0)
    assert a == b
    # resampling whole patients: the short-seizure gain can only be 0, 0.5 or 1
    assert a["d_sensitivity_short_ci_low"] == 0.0 and a["d_sensitivity_short_ci_high"] == 1.0
    assert a["d_sensitivity_ci_low"] == a["d_sensitivity_ci_high"] == 0.0
    assert a["n_detected_both"] == 2 and a["d_latency_median_both_s"] == -3.0
