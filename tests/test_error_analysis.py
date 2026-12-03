import numpy as np
import pandas as pd
import pytest

from modeling.error_analysis import (DURATION_LABELS, duration_bin, event_table, false_alarm_concentration,
                                     miss_category, model_agreement, percentile_of, postprocessing_events,
                                     postprocessing_steps, timelines_for)
from modeling.events import BASELINE, PostProcessing


def _ann(n_seconds, **marks):
    ann = np.zeros((3, n_seconds))
    for e, spans in marks.items():
        for a, b in spans:
            ann["ABC".index(e), a:b] = 1
    return ann


def _pred(scores, subject_id=1, fold=0):
    """12 s windows every 6 s. Window k scores seconds [6k + 6, 6k + 12) (window 0: [0, 12))."""
    start = np.arange(len(scores)) * 6.0
    return pd.DataFrame({"subject_id": subject_id, "start_s": start, "end_s": start + 12.0, "label": 0,
                         "eligible": True, "score": np.asarray(scores, float), "fold": fold})


def _one_event(event_scores, min_duration_s=0, threshold=0.9):
    """20 windows; background scores 0..0.5 rising; event [60, 72) scored by windows 9 and 10."""
    scores = np.linspace(0, 0.5, 20)
    scores[[9, 10]] = event_scores
    timelines, events = timelines_for(_pred(scores), {1: _ann(126, A=[(60, 72)], B=[(60, 72)])}, [1])
    return event_table(timelines, events, {0: (PostProcessing(1, min_duration_s), threshold)}).iloc[0]


def test_duration_bins():
    bins = duration_bin([5, 12, 29, 30, 60, 119, 120, 500])
    assert list(bins) == ["<12 s", "12-30 s", "12-30 s", "30-60 s", "60-120 s", "60-120 s", ">=120 s", ">=120 s"]
    assert list(bins.categories) == list(DURATION_LABELS)


def test_percentile_is_share_strictly_below():
    bg = np.sort(np.arange(100.0))
    np.testing.assert_allclose(percentile_of(bg, [-1, 0, 50, 99, 1000]), [0, 0, 0.5, 0.99, 1.0])


def test_miss_categories():
    out = miss_category(detected=[True, False, False, False, False], peak_score=[1, 1, 0.5, 0.5, 0.5],
                        threshold=[0.9] * 5, peak_pct=[1, 1, 0.995, 0.95, 0.5])
    assert out.tolist() == ["detected", "crossed, too short", "near miss (>= p99)", "elevated (p90-p99)",
                            "low (< p90)"]


def test_event_table_outcomes():
    assert _one_event([1.0, 1.0]).outcome == "detected"
    near = _one_event([0.8, 0.8])                      # above every background second, below 0.9
    assert near.outcome == "near miss (>= p99)" and near.peak_pct == 1.0
    assert _one_event([0.0, 0.0]).outcome == "low (< p90)"
    short = _one_event([1.0, 0.0], min_duration_s=12)  # 6 s above threshold, minimum 12 s
    assert short.outcome == "crossed, too short" and not short.detected


def test_event_table_latency_and_duration_bin():
    row = _one_event([1.0, 1.0])
    assert row.latency_s == 66 - 60 and row.duration_bin == "12-30 s"   # window 9 ends at 66 s


def test_false_alarm_concentration():
    patients = pd.DataFrame({"model": "M", "operating_point": "baseline", "subject_id": range(10),
                             "n_false_alarms": [50, 30, 10, 5, 5, 0, 0, 0, 0, 0],
                             "n_events": [1, 0, 1, 0, 0, 0, 0, 0, 0, 0],
                             "hot_background_frac": np.linspace(1, 0, 10), "fa_per_h": [50, 30, 10, 5, 5, 0, 0, 0, 0, 0]})
    row = false_alarm_concentration(patients).iloc[0]
    assert (row.patients_with_fa, row.patients_for_50pct, row.patients_for_80pct) == (5, 1, 2)
    assert row.top5_share == 1.0 and row.fa_in_seizure_patients == 60
    assert row.spearman_hot_background_vs_fa_per_h > 0.9


def test_model_agreement_counts_models_per_event():
    ev = pd.DataFrame({"model": ["A", "B", "C"] * 2, "operating_point": "baseline", "event_row": [0] * 3 + [1] * 3,
                       "duration_bin": pd.Categorical(["<12 s"] * 6, categories=DURATION_LABELS),
                       "detected": [True, False, True, False, False, False]})
    a = model_agreement(ev)
    got = a[a.n_events > 0].set_index("n_models_detected").n_events.to_dict()
    assert got == {0: 1, 2: 1}


def test_postprocessing_events_new_and_lost():
    ev = pd.DataFrame({"model": "M", "event_row": [0, 0, 1, 1, 2, 2], "subject_id": [1, 1, 1, 1, 2, 2],
                       "duration_s": [10, 10, 40, 40, 90, 90],
                       "operating_point": ["baseline", "postprocessed"] * 3,
                       "detected": [True, True, False, True, False, True]})
    row = postprocessing_events(ev).iloc[0]
    assert (row.both, row.new_with_postprocessing, row.lost_with_postprocessing, row.neither) == (1, 2, 0, 0)
    assert row.new_in_patients_without_baseline_detection == 1 and row.new_median_duration_s == 65


@pytest.mark.parametrize("seed", range(3))
def test_merging_never_changes_detected_events(seed):
    rng = np.random.default_rng(seed)
    preds, anns = [], {}
    for s in range(1, 7):
        anns[s] = _ann(186, A=[(60, 100)], B=[(60, 100)])
        preds.append(_pred(rng.random(30), subject_id=s, fold=s % 2))
    timelines, events = timelines_for(pd.concat(preds), anns, [1, 3])
    cfg = PostProcessing(3, 12, 30)
    points = {"baseline": {0: (BASELINE, 0.7), 1: (BASELINE, 0.7)}, "postprocessed": {0: (cfg, 0.5), 1: (cfg, 0.5)}}
    steps = postprocessing_steps(timelines, events, points).set_index("step")
    assert steps.loc["+ merge (selected)", "n_detected"] == steps.loc["+ min duration", "n_detected"]
    assert steps.loc["+ min duration", "n_detected"] <= steps.loc["threshold + smoothing", "n_detected"]
    assert steps.loc["+ merge (selected)", "n_detections"] <= steps.loc["+ min duration", "n_detections"]
