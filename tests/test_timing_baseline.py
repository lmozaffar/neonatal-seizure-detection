import numpy as np
import pandas as pd

from modeling.events import PostProcessing, Timeline, match
from modeling.protocols import MAJORITY
from modeling.timing_baseline import alarms, two_threshold


def _tl(score, event, decision=None):
    n = len(score)
    return Timeline(subject_id=np.ones(n, int), fold=np.zeros(n, int), second=np.arange(n), score=np.asarray(score, float),
                    decision_s=np.arange(n, dtype=float) + 6 if decision is None else decision,   # decided 6 s later
                    evaluable=np.ones(n, bool), event=np.asarray(event), ambiguous=np.zeros(n, bool))


def _events(spans):
    return pd.DataFrame({"start_s": [a for a, _ in spans], "end_s": [b for _, b in spans],
                         "duration_s": [b - a for a, b in spans], "fold": 0, "evaluable_s": [b - a for a, b in spans],
                         "subject_id": 1})


def test_alarm_time_includes_decision_lag_and_minimum_duration():
    score = np.zeros(100); score[20:40] = 1.0
    event = np.full(100, -1); event[20:40] = 0
    tl, ev = _tl(score, event), _events([(20, 40)])
    cfg = PostProcessing(1, 12, 0)
    o = alarms(tl, ev, 0.5, 0.5, cfg, MAJORITY)
    # 12th flagged second is second 31, decided at 37: latency 17 s, inside the seizure (end 40) -> timely
    assert o["latency"][0] == 17 and o["timely"][0] and o["standard"][0]
    assert o["within_30"][0] and not o["within_15"][0]
    ref = match(tl, 0.5, 1, 12, 0)
    assert ref["det_alarm_s"][0] == 37


def test_alarm_after_seizure_end_is_standard_but_not_timely():
    score = np.zeros(100); score[30:60] = 1.0
    event = np.full(100, -1); event[30:40] = 0
    tl, ev = _tl(score, event), _events([(30, 40)])
    o = alarms(tl, ev, 0.5, 0.5, PostProcessing(1, 12, 0), MAJORITY)
    assert o["standard"][0] and not o["timely"][0]           # alarm at 41 + 6 = 47 > end 40


def test_alarm_active_before_onset_is_ongoing_not_new():
    score = np.zeros(200); score[10:120] = 1.0
    event = np.full(200, -1); event[80:100] = 0
    tl, ev = _tl(score, event), _events([(80, 100)])
    o = alarms(tl, ev, 0.5, 0.5, PostProcessing(1, 0, 0), MAJORITY)
    assert o["standard"][0] and o["ongoing"][0] and not o["timely"][0] and not np.isfinite(o["latency"][0])


def test_two_threshold_credit_needs_high_seconds_inside():
    score = np.zeros(100); score[10:60] = 0.5; score[50] = 0.9
    event = np.full(100, -1); event[20:30] = 0
    tl, ev = _tl(score, event), _events([(20, 30)])
    o = alarms(tl, ev, 0.4, 0.8, PostProcessing(1, 0, 0), MAJORITY)
    assert not o["standard"][0] and o["fa"].sum() == 1     # confirmation outside: no credit, counts as a false alarm


def test_equal_thresholds_reproduce_match():
    rng = np.random.default_rng(0)
    event = np.full(400, -1)
    event[50:80], event[200:210] = 0, 1
    tl = _tl(rng.random(400), event)
    for t, d, g in ((0.8, 0, 0), (0.7, 3, 5), (0.9, 1, 12)):
        ref, mine = match(tl, t, 2, d, g), two_threshold(tl, t, t, 2, d, g)
        for k in ("det_start", "det_end", "det_alarm_s", "det_n_events", "det_ambiguous", "event_detected", "event_alarm_s"):
            assert np.array_equal(ref[k], mine[k]), k


def test_consolidation_free_count_splits_distant_confirmations():
    score = np.zeros(100)
    score[10:90] = 0.5
    score[[20, 70]] = 0.9                                 # two confirmations 50 s apart in one region, no event
    out = two_threshold(_tl(score, np.full(100, -1)), 0.4, 0.8, 0, 0, 10)
    assert len(out["det_start"]) == 1 and out["pieces"][0] == 2
