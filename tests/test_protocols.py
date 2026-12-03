import numpy as np
import pandas as pd

from modeling.events import (BASELINE, COUNT_COLUMNS, PostProcessing, build_timeline, fold_counts, lofo_choice, match,
                             postprocess_grid)
from modeling.phase1_froc import choose, protocol_fold_curves, protocol_timelines
from modeling.protocols import (MAJORITY, PUBLISHED, UNANIMOUS, as_scan_counts, build_protocol_timeline,
                                hours_agreed_by_fold, protocol_fold_counts, protocol_metrics, protocol_seconds)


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


# ---- reference definitions --------------------------------------------------------

def test_majority_timeline_equals_events_build_timeline():
    rng = np.random.default_rng(0)
    ann1 = _ann(120, A=[(10, 30), (60, 64)], B=[(12, 30), (60, 64)], C=[(40, 50)])
    ann1[1, 100] = np.nan
    ann2 = _ann(90, A=[(20, 40)], B=[(25, 45)], C=[(20, 40)])
    pred = pd.concat([_pred(rng.random(19), 1, 0), _pred(rng.random(14), 2, 1, eligible=rng.random(14) > 0.2)])
    annotations = {1: ann1, 2: ann2}
    tl_a, ev_a = build_timeline(pred, annotations)
    tl_b, ev_b = build_protocol_timeline(pred, annotations, MAJORITY)
    pd.testing.assert_frame_equal(ev_a, ev_b)
    for name in tl_a.__dataclass_fields__:
        np.testing.assert_array_equal(getattr(tl_a, name), getattr(tl_b, name), err_msg=name)


def test_unanimous_needs_all_three_and_two_votes_become_ambiguous():
    ann = _ann(60, A=[(12, 20), (30, 40)], B=[(12, 20), (30, 40)], C=[(12, 20)])
    annotated, reference, ambiguous = protocol_seconds(ann, UNANIMOUS)
    assert reference[12:20].all() and not reference[30:40].any()
    assert ambiguous[30:40].all() and not ambiguous[12:20].any()


def test_published_drops_short_all3_runs_into_ambiguous():
    ann = _ann(80, A=[(10, 15), (30, 42)], B=[(10, 15), (30, 42)], C=[(10, 15), (30, 42)])
    _, reference, ambiguous = protocol_seconds(ann, PUBLISHED)
    assert not reference[10:15].any() and ambiguous[10:15].all()          # 5 s: not an event
    assert reference[30:42].all() and not ambiguous[30:42].any()          # 12 s: an event


def test_hours_agreed_excludes_disagreement():
    ann = _ann(120, A=[(10, 40)], B=[(10, 20)], C=[(10, 20)])             # 10 s all-3, 20 s by A only
    tl, _ = build_protocol_timeline(_pred(np.zeros(19)), {1: ann}, UNANIMOUS)
    assert np.isclose(hours_agreed_by_fold(tl).loc[0], (120 - 20) / 3600)   # 19 windows reach 120 s


def test_published_false_alarms_ignore_any_expert_mark_and_use_agreed_hours():
    # all-3 event [60, 72); expert A alone marks [24, 30); detections at [24, 36) and [84, 96).
    ann = _ann(120, A=[(24, 30), (60, 72)], B=[(60, 72)], C=[(60, 72)])
    scores = np.zeros(19)
    scores[[3, 4, 9, 10, 13, 14]] = 1.0          # windows 3-4 score [24, 36), 9-10 [60, 72), 13-14 [84, 96)
    for protocol, fa, hours in [(UNANIMOUS, 2, 120), (PUBLISHED, 1, 114)]:
        tl, events = build_protocol_timeline(_pred(scores), {1: ann}, protocol)
        m = protocol_metrics(protocol_fold_counts(tl, events, match(tl, 0.5, len(events))), protocol)
        assert m["n_detected"] == 1 and m["n_false_alarms_protocol"] == fa
        assert np.isclose(m["hours_protocol"], hours / 3600)


def test_as_scan_counts_changes_only_published_columns():
    c = pd.DataFrame({k: [float(i + 1)] for i, k in enumerate(COUNT_COLUMNS)}).assign(hours_agreed=0.5)
    pd.testing.assert_frame_equal(as_scan_counts(c, MAJORITY), c)
    s = as_scan_counts(c, PUBLISHED)
    assert s.n_false_alarms.iloc[0] == c.n_false_alarms_lenient.iloc[0] and s.hours.iloc[0] == 0.5


# ---- choices do not see the held-out fold -----------------------------------------

def _three_folds():
    rng = np.random.default_rng(1)
    preds, annotations = [], {}
    for sid in range(1, 7):
        n = 40
        scores = rng.random(n) * 0.5
        ann = _ann(n * 6 + 6, A=[(60, 90)], B=[(60, 90)], C=[(60, 90)])
        scores[9:14] += 0.5
        preds.append(_pred(scores, sid, fold=(sid - 1) % 3))
        annotations[sid] = ann
    return pd.concat(preds, ignore_index=True), annotations


def test_choice_for_a_fold_ignores_that_folds_counts():
    pred, annotations = _three_folds()
    configs = postprocess_grid((1, 3), (0, 12), (0, 6))
    timelines, events = protocol_timelines(pred, annotations, PUBLISHED, {1, 3})
    fc = protocol_fold_curves(timelines, events, configs)
    before, _ = choose(fc, configs, PUBLISHED, 1.0)
    changed = fc.copy()
    hit = changed.fold == 0
    changed.loc[hit, "n_detected"] = 0                     # fold 0 looks hopeless, with many false alarms
    changed.loc[hit, "n_false_alarms_lenient"] += 1000
    changed.loc[hit, "n_false_alarms"] += 1000
    after, _ = choose(changed, configs, PUBLISHED, 1.0)
    for method in ("baseline", "postprocessed"):
        assert before[method][0] == after[method][0]
    assert after["baseline"][0][0] == BASELINE


def test_majority_choice_matches_events_lofo_choice():
    pred, annotations = _three_folds()
    configs = [BASELINE, PostProcessing(3, 12, 6)]
    timelines, events = protocol_timelines(pred, annotations, MAJORITY, {1, 3})
    fc = protocol_fold_curves(timelines, events, configs)
    chosen, _ = choose(fc, configs, MAJORITY, 1.0)
    base_rows = fc[(fc.smooth == 1) & (fc.min_duration_s == 0) & (fc.merge_gap_s == 0)]
    expected = lofo_choice(base_rows[["fold", "threshold", *COUNT_COLUMNS]], 1.0).threshold
    assert {f: t for f, (_, t) in chosen["baseline"].items()} == expected.to_dict()
    # fold_counts is unchanged by the extra hours_agreed column
    tl = timelines[1]
    m = match(tl, 0.5, len(events))
    pd.testing.assert_frame_equal(protocol_fold_counts(tl, events, m)[COUNT_COLUMNS], fold_counts(tl, events, m))
