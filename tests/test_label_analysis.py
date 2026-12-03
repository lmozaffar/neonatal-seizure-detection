import numpy as np
import pandas as pd
import pytest

from helsinki.labeling import label_windows
from modeling.label_analysis import (convlstm_context, event_labels, event_window_table, rule_labels,
                                     subject_seconds, training_positives, window_sums)
from modeling.events import build_timeline


def _ann(n_seconds, **marks):
    ann = np.zeros((3, n_seconds))
    for e, spans in marks.items():
        for a, b in spans:
            ann["ABC".index(e), a:b] = 1
    return ann


def _windows(n_windows, subject_id=1, fold=0, eligible=True):
    start = np.arange(n_windows) * 6.0
    return pd.DataFrame({"subject_id": subject_id, "start_s": start, "end_s": start + 12.0, "eligible": eligible,
                         "fold": fold, "score": 0.0})


def _labelled(n_windows, ann, eligible=True):
    """Windows with label, consensus_s and train as main() builds them; plus events."""
    w = _windows(n_windows, eligible=eligible)
    sec = subject_seconds(ann, int(w.end_s.max()))
    w["consensus_s"] = window_sums(sec["consensus"], w.start_s, 12).astype(int)
    w["any_expert_s"] = window_sums(sec["any_expert"], w.start_s, 12).astype(int)
    w["label"] = rule_labels(w.consensus_s, w.any_expert_s, window_sums(sec["annotated"], w.start_s, 12), 12,
                             "conservative")
    w["train"] = w.label.isin([0, 1]) & w.eligible
    _, events = build_timeline(w, {1: ann})
    return w, events


def test_window_sums():
    np.testing.assert_array_equal(window_sums(np.r_[np.zeros(10), np.ones(10)], [0, 6, 12], 6), [0, 2, 6])


@pytest.mark.parametrize("seed", range(3))
def test_conservative_rule_reproduces_label_windows(seed):
    rng = np.random.default_rng(seed)
    ann = (rng.random((3, 120)) < 0.3).astype(float)
    ann[:, 100:] = np.nan
    w = _windows(18)
    expected = label_windows(w[["subject_id", "start_s", "end_s"]], ann).label.to_numpy()
    sec = subject_seconds(ann, 120)
    got = rule_labels(window_sums(sec["consensus"], w.start_s, 12), window_sums(sec["any_expert"], w.start_s, 12),
                      window_sums(sec["annotated"], w.start_s, 12), 12, "conservative")
    keep = (w.end_s <= 100).to_numpy()                 # the alternative rule needs full annotation for 1 as well
    np.testing.assert_array_equal(got[keep], expected[keep])


def test_alternative_rules():
    cons, anyx, ann = np.array([0, 2, 6, 0]), np.array([0, 2, 6, 3]), np.array([12, 12, 12, 12])
    assert rule_labels(cons, anyx, ann, 12, "conservative").tolist() == [0, -1, 1, -1]
    assert rule_labels(cons, anyx, ann, 12, "any_overlap").tolist() == [0, 1, 1, -1]
    assert rule_labels(cons, anyx, ann, 12, "binary50").tolist() == [0, 0, 1, 0]
    assert rule_labels(np.array([2]), np.array([2]), np.array([4]), 4, "conservative").tolist() == [1]


def test_short_event_has_only_ambiguous_windows():
    w, events = _labelled(10, _ann(66, A=[(20, 24)], B=[(20, 24)]))   # 4 s seizure
    ev = event_labels(w, events, event_window_table(w, events)).iloc[0]
    assert (ev.n_windows, ev.n_ambiguous, ev.n_positive_train, ev.covered_frac) == (2, 2, 0, 0)
    assert ev.best_window_overlap_s == 4 and ev.duration_bin == "<12 s"


def test_ten_second_event_coverage():
    # [26, 36): window [24, 36) has 10 s -> positive; [18, 30) 4 s and [30, 42) 6 s.
    w, events = _labelled(10, _ann(66, A=[(26, 36)], B=[(26, 36)]))
    ev = event_labels(w, events, event_window_table(w, events)).iloc[0]
    assert (ev.n_windows, ev.n_positive, ev.n_ambiguous) == (3, 2, 1)
    assert ev.covered_frac == 1.0                      # [24, 36) and [30, 42) cover all 10 s


def test_ineligible_positive_windows_do_not_count_as_training():
    eligible = np.ones(10, bool)
    eligible[[4, 5]] = False
    w, events = _labelled(10, _ann(66, A=[(26, 36)], B=[(26, 36)]), eligible=eligible)
    ev = event_labels(w, events, event_window_table(w, events)).iloc[0]
    assert (ev.n_positive, ev.n_positive_train, ev.n_ineligible) == (2, 0, 2)


def test_training_positives_and_convlstm_context():
    w, events = _labelled(20, _ann(126, A=[(30, 60)], B=[(30, 60)]))   # 30 s event
    pairs = event_window_table(w, events)
    ev = event_labels(w, events, pairs)
    tp = training_positives(w, pairs, ev).set_index("duration_bin")
    # windows starting at 24, 30, ..., 54 each hold >= 6 s of [30, 60)
    assert tp.loc["30-60 s", "positive_train_windows"] == ev.n_positive_train.sum() == 6
    assert tp.share_of_positives.sum() == pytest.approx(1.0)
    ctx = convlstm_context(w, pairs, ev).set_index("duration_bin").loc["30-60 s"]
    # their 5 previous windows contain seizure 0, 1, 2, 3, 4 and 5 times
    assert ctx.positive_targets == 6 and ctx.mean_context_with_seizure == pytest.approx(2.5)
    assert ctx.share_no_seizure_context == ctx.share_full_seizure_context == pytest.approx(1 / 6)


def test_score_by_event_duration_groups_windows_by_seizure_content():
    from modeling.label_analysis import score_by_event_duration
    w, events = _labelled(20, _ann(126, A=[(30, 60)], B=[(30, 60)]))
    pairs = event_window_table(w, events)
    ev = event_labels(w, events, pairs)
    pct = np.where(w.consensus_s == 12, 0.995, 0.5)
    t = score_by_event_duration(w, pairs, ev, {"M": pct}).set_index("seizure_in_window")
    assert t.loc["12 s (whole window)", "n_windows"] == 4 and t.loc["12 s (whole window)", "share_above_p99"] == 1
    assert t.loc["6-11 s", "share_above_p99"] == 0 and (t.duration_bin == "30-60 s").all()


def test_score_by_time_since_onset():
    from modeling.label_analysis import score_by_time_since_onset
    w, events = _labelled(30, _ann(186, A=[(30, 120)], B=[(30, 120)]))   # 90 s seizure
    pairs = event_window_table(w, events)
    pct = np.where(w.start_s >= 90, 0.995, 0.5)
    t = score_by_time_since_onset(w, pairs, events, {"M": pct}).set_index("window_start_after_onset")
    # whole-seizure windows start at 30, 36, ..., 108: 0, 6 (0-12 s), 12-24 (12-30 s), 30-54, 60-78
    assert t.n_windows.to_dict() == {"0-12 s": 2, "12-30 s": 3, "30-60 s": 5, ">=60 s": 4}
    assert t.loc[">=60 s", "share_above_p99"] == 1 and t.loc["0-12 s", "share_above_p99"] == 0
