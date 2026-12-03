"""Synthetic-data tests of modeling.short_postprocess and its rules. No real predictions, annotations or EEG are read."""

import itertools
import json

import numpy as np
import pandas as pd
import pytest

import modeling.short_fusion as sf
import modeling.short_postprocess as sp
import modeling.short_postprocess_rules as rules
from modeling.dual_threshold import combined_timeline
from modeling.ensemble import KEY_COLUMNS
from modeling.events import PostProcessing, match, smooth_scores
from modeling.phase1_froc import protocol_timelines, run_model
from modeling.phase2_evaluate import arm_tables, comparison_row
from modeling.phase2_features import FEATURE_SET_NAME
from modeling.protocols import MAJORITY, build_protocol_timeline, protocol_fold_counts
from modeling.short_postprocess_rules import (CHANNEL_FIRST, K_OF_N, MERGE_FIRST, RULE_SETS, SHORT_SMOOTHING, Rule,
                                              channel_first_frame, classify_loss, flagged_timeline, persistence_known, phase2_rule,
                                              rule_match, window_index)

GIB = 1024 ** 3
SMALL_CONFIGS = (PostProcessing(), PostProcessing(1, 12, 0), PostProcessing(3, 0, 30), PostProcessing(3, 12, 30))
SPEC = sp.Spec(protocols=("majority",), fa_targets=(1.0,), r0_configs=SMALL_CONFIGS, n_boot=30, top_k_short=2)
PHASE2_SPEC = sf.Spec(configs=SMALL_CONFIGS, protocols=("majority",), fa_targets=(1.0,))
HASHES = {"A1": "a" * 64, "C1": "c" * 64, "C1_channels": "d" * 64}
KN = lambda k, n: Rule("t", K_OF_N, k=k, n=n)                        # noqa: E731
MF = lambda gap, m: Rule("t", MERGE_FIRST, gap_windows=gap, min_windows=m)      # noqa: E731


# ---- synthetic windows ----------------------------------------------------------------

def window_frame(scores, subject=1, eligible=None, fold=0):
    scores = np.asarray(scores, float)
    start = np.arange(len(scores)) * 6.0
    return pd.DataFrame({"subject_id": subject, "start_s": start, "end_s": start + 12, "label": 0,
                         "eligible": True if eligible is None else eligible, "fold": fold, "score": scores})


def annotations_for(frame, events=()):
    out = {}
    for sid, g in frame.groupby("subject_id"):
        ann = np.zeros((3, int(g.end_s.max())))
        for s, a, b in events:
            if s == sid:
                ann[:, a:b] = 1
        out[int(sid)] = ann
    return out


def timeline(frame, events=(), annotations=None):
    return build_protocol_timeline(frame, annotations or annotations_for(frame, events), MAJORITY)


def known_by_decision(tl, rule, threshold=0.5):
    index = window_index(tl)
    known = persistence_known(index, threshold, rule)
    return {int(s): dict() for s in np.unique(tl.subject_id)} | {}, index, known


def kept_map(index, known):
    out = {}
    for w in np.flatnonzero(np.isfinite(known)):
        out.setdefault(int(index.subject[w]), {})[float(index.decision[w])] = float(known[w])
    return out


def oracle(on, rule):
    """Plain-Python definition of the rule on grid slots: {decision of a kept window: its known time}."""
    decision = lambda i: i * 6.0 + 12                                 # noqa: E731
    known = {}
    if rule.family == K_OF_N:
        for i, active in enumerate(on):
            low = max(0, i - rule.n + 1)
            if active and sum(on[low:i + 1]) >= rule.k:
                for j in range(low, i + 1):
                    if on[j]:
                        known.setdefault(j, i)
    else:
        chain = []
        chains = []
        last = None
        for i, active in enumerate(on):
            if not active:
                continue
            if last is not None and i - last - 1 > rule.gap_windows:
                chains.append(chain)
                chain = []
            chain.append(i)
            last = i
        if chain:
            chains.append(chain)
        for c in chains:
            if len(c) >= rule.min_windows:
                for j in c:
                    known[j] = max(j, c[rule.min_windows - 1])
    return {decision(j): decision(i) for j, i in known.items()}


ALL_PATTERNS = list(itertools.product([0, 1], repeat=10))


@pytest.fixture(scope="module")
def exhaustive():
    """Every 10-window on/off pattern, one subject each."""
    frames = [window_frame(bits, subject=i + 1) for i, bits in enumerate(ALL_PATTERNS)]
    return timeline(pd.concat(frames, ignore_index=True))[0]


# ---- frozen rule sets ----------------------------------------------------------------

def test_rule_sets_are_the_approved_eight_and_twelve():
    assert [r.rule_id for r in RULE_SETS["A1"]] == ["KN1", "KN2", "MF1", "MF2", "S1", "S2", "S3", "S4"]
    assert [r.rule_id for r in RULE_SETS["C1"]] == [r.rule_id for r in RULE_SETS["A1"]] + ["CF1", "CF2", "CF3", "CF4"]
    assert not any(r.family == CHANNEL_FIRST for r in RULE_SETS["A1"])
    by_id = {r.rule_id: r for r in RULE_SETS["C1"]}
    assert (by_id["KN1"].k, by_id["KN1"].n, by_id["KN2"].k, by_id["KN2"].n) == (2, 3, 3, 5)
    assert (by_id["MF1"].gap_windows, by_id["MF1"].min_windows, by_id["MF2"].gap_windows, by_id["MF2"].min_windows) == (2, 2, 1, 3)
    for prefix in ("S", "CF"):
        assert [(by_id[f"{prefix}{i}"].smooth, by_id[f"{prefix}{i}"].min_duration_s) for i in range(1, 5)] == [(2, 0), (2, 12), (3, 0), (3, 12)]
    assert all(r.merge_gap_s == 30 for r in RULE_SETS["C1"])


def test_frozen_hash_matches_and_any_change_is_refused():
    assert rules.ruleset_sha256() == rules.FROZEN_RULES_SHA256
    sp.check_frozen_rules()
    changed = {**RULE_SETS, "A1": RULE_SETS["A1"][:-1]}
    assert rules.ruleset_sha256(changed) != rules.FROZEN_RULES_SHA256


def test_no_two_frozen_rules_share_a_definition():
    defined = [tuple(v for f, v in vars(r).items() if f != "rule_id") for r in RULE_SETS["C1"]]
    assert len(set(defined)) == len(defined)


def test_s3_s4_are_in_the_phase2_grid_and_k2_rules_are_not():
    grid = {(c.smooth, c.min_duration_s, c.merge_gap_s) for c in SMALL_CONFIGS} | {(3, 0, 30), (3, 12, 30)}
    assert (3, 0, 30) in grid and (3, 12, 30) in grid
    full = {(c.smooth, c.min_duration_s, c.merge_gap_s) for c in sp.Spec().r0_configs}
    assert not any(c[0] == 2 for c in full)


# ---- rule algebra --------------------------------------------------------------------

def test_two_of_three_is_exactly_merge_gap_one_slot_min_two(exhaustive):
    index = window_index(exhaustive)
    assert np.array_equal(persistence_known(index, 0.5, KN(2, 3)), persistence_known(index, 0.5, MF(1, 2)))


def test_two_of_four_is_exactly_mf1(exhaustive):
    index = window_index(exhaustive)
    mf1 = next(r for r in RULE_SETS["A1"] if r.rule_id == "MF1")
    assert np.array_equal(persistence_known(index, 0.5, KN(2, 4)), persistence_known(index, 0.5, mf1))


def test_nesting_of_the_frozen_persistence_rules(exhaustive):
    index = window_index(exhaustive)
    by_id = {r.rule_id: np.isfinite(persistence_known(index, 0.5, r)) for r in RULE_SETS["A1"][:4]}
    assert not (by_id["MF2"] & ~by_id["KN2"]).any() and (by_id["KN2"] & ~by_id["MF2"]).any()
    assert not (by_id["KN1"] & ~by_id["MF1"]).any() and (by_id["MF1"] & ~by_id["KN1"]).any()
    assert not (by_id["KN2"] & ~by_id["MF1"]).any() and (by_id["MF1"] & ~by_id["KN2"]).any()
    assert (by_id["KN2"] & ~by_id["KN1"]).any()         # 10011: 3-of-5 keeps the first window, 2-of-3 does not


def test_frozen_persistence_rules_are_pairwise_distinct(exhaustive):
    index = window_index(exhaustive)
    keeps = [persistence_known(index, 0.5, r) for r in RULE_SETS["A1"][:4]]
    for a, b in itertools.combinations(keeps, 2):
        assert not np.array_equal(a, b)


def test_every_pattern_matches_the_plain_python_definition(exhaustive):
    index = window_index(exhaustive)
    for rule in RULE_SETS["A1"][:4]:
        actual = kept_map(index, persistence_known(index, 0.5, rule))
        for i, bits in enumerate(ALL_PATTERNS):
            assert actual.get(i + 1, {}) == oracle(list(map(bool, bits)), rule), (rule.rule_id, bits)


def test_random_patterns_with_ineligible_windows_match_the_definition():
    rng = np.random.default_rng(1)
    frames, on_of = [], {}
    for sid in range(1, 201):
        bits = rng.random(40) < 0.35
        eligible = rng.random(40) > 0.2
        eligible[0] = True
        frames.append(window_frame(bits.astype(float), subject=sid, eligible=eligible))
        on_of[sid] = list(bits & eligible)
    tl = timeline(pd.concat(frames, ignore_index=True))[0]
    index = window_index(tl)
    for rule in RULE_SETS["A1"][:4]:
        actual = kept_map(index, persistence_known(index, 0.5, rule))
        for sid, on in on_of.items():
            assert actual.get(sid, {}) == oracle(on, rule)


def test_duration_counts_flagged_windows_so_more_evidence_never_loses():
    for bits, expected in (([0, 1, 1, 0], 0), ([0, 1, 0, 1, 0], 0), ([0, 1, 1, 1, 0], 3), ([0, 1, 1, 0, 1, 0], 3)):
        index = window_index(timeline(window_frame(bits))[0])
        assert np.isfinite(persistence_known(index, 0.5, MF(1, 3))).sum() == expected


def test_a_lone_twelve_second_first_window_passes_d12_but_not_two_windows():
    frame = window_frame([1, 0, 0, 0])
    tl, events = timeline(frame)
    assert np.isfinite(persistence_known(window_index(tl), 0.5, MF(1, 2))).sum() == 0
    assert len(match(tl, 0.5, len(events), 12, 0)["det_start"]) == 1


def test_ineligible_window_is_off_but_keeps_its_grid_slot():
    frame = window_frame([1, 1, 1], eligible=[True, False, True])
    index = window_index(timeline(frame)[0])
    known = persistence_known(index, 0.5, KN(2, 3))
    assert np.isfinite(known).all() and known.tolist() == [24.0, 24.0]
    assert index.position.tolist() == [0, 2]
    assert np.isfinite(persistence_known(index, 0.5, KN(2, 2))).sum() == 0


def test_patterns_never_link_across_subjects():
    frames = [window_frame([0, 0, 1], subject=1), window_frame([1, 0, 0], subject=2)]
    index = window_index(timeline(pd.concat(frames, ignore_index=True))[0])
    for rule in (KN(2, 3), MF(5, 2)):
        assert np.isfinite(persistence_known(index, 0.5, rule)).sum() == 0


def test_threshold_uses_at_or_above_and_infinity_flags_nothing():
    index = window_index(timeline(window_frame([0.5, 0.5, 0.4]))[0])
    assert np.isfinite(persistence_known(index, 0.5, KN(2, 3))).sum() == 2
    assert np.isfinite(persistence_known(index, np.inf, KN(2, 3))).sum() == 0


def test_a_non_persistence_rule_is_refused_by_persistence_known():
    with pytest.raises(ValueError):
        persistence_known(window_index(timeline(window_frame([1, 1]))[0]), 0.5, Rule("x", SHORT_SMOOTHING, 2))


# ---- causality and alarm timing ------------------------------------------------------

@pytest.mark.parametrize("rule", RULE_SETS["A1"][:4], ids=lambda r: r.rule_id)
def test_online_oracle_a_prefix_gives_the_same_alarms_as_the_full_recording(rule):
    rng = np.random.default_rng(2)
    bits = (rng.random(120) < 0.3).astype(float)
    frame = window_frame(bits)
    full_index = window_index(timeline(frame)[0])
    full = persistence_known(full_index, 0.5, rule)
    decided = dict(zip(full_index.decision.tolist(), full.tolist()))
    for end in range(3, 120):
        prefix = window_frame(bits[:end])
        index = window_index(timeline(prefix)[0])
        now = float(prefix.end_s.max())
        known = persistence_known(index, 0.5, rule)
        for d, k in zip(index.decision.tolist(), known.tolist()):
            if k <= now:
                assert decided[d] == k
            if decided[d] <= now:
                assert k == decided[d]


@pytest.mark.parametrize("rule", RULE_SETS["A1"][:4], ids=lambda r: r.rule_id)
def test_known_time_is_never_before_the_windows_own_decision_and_never_decreases(rule):
    rng = np.random.default_rng(3)
    index = window_index(timeline(window_frame((rng.random(300) < 0.4).astype(float)))[0])
    known = persistence_known(index, 0.5, rule)
    kept = np.isfinite(known)
    assert (known[kept] >= index.decision[kept]).all()
    assert (np.diff(known[kept]) >= 0).all()


def test_alarm_is_the_decision_of_the_window_that_first_satisfies_the_rule():
    index = window_index(timeline(window_frame([0, 1, 0, 1, 1, 0]))[0])
    decisions = dict(zip(index.decision.tolist(), persistence_known(index, 0.5, KN(2, 3)).tolist()))
    assert decisions[18.0] == 30.0 and decisions[30.0] == 30.0 and decisions[36.0] == 36.0
    decisions = dict(zip(index.decision.tolist(), persistence_known(index, 0.5, MF(1, 3)).tolist()))
    assert decisions[18.0] == 36.0 and decisions[30.0] == 36.0 and decisions[36.0] == 36.0


def test_rule_match_credits_the_retrospective_window_and_reports_the_later_alarm():
    scores = np.zeros(30)
    scores[[10, 11]] = 1
    tl, events = timeline(window_frame(scores), events=[(1, 66, 70)])
    m = rule_match(tl, KN(2, 3), 0.5, len(events))
    assert bool(m["event_detected"][0]) and m["event_alarm_s"][0] == 78.0
    assert m["on"][tl.second == 66].all() and m["on"][tl.second == 77].all()


def test_a_single_on_window_raises_no_persistence_alarm():
    scores = np.zeros(30)
    scores[10] = 1
    tl, events = timeline(window_frame(scores), events=[(1, 66, 72)])
    assert not rule_match(tl, KN(2, 3), 0.5, len(events))["event_detected"][0]


def test_gaps_are_never_filled_and_the_alarm_merge_is_the_phase2_merge():
    scores = np.zeros(40)
    scores[[10, 12]] = 1
    tl, events = timeline(window_frame(scores))
    m = rule_match(tl, Rule("t", MERGE_FIRST, gap_windows=1, min_windows=2), 0.5, len(events))
    assert m["on"][tl.second == 66].all() and not m["on"][tl.second == 72].any() and m["on"][tl.second == 78].all()
    assert len(m["det_start"]) == 1
    scores[[10, 12, 13]], scores[[11]] = 1, 0
    two = np.zeros(60)
    two[[5, 6, 12, 13]] = 1                 # kept runs 24 s apart: one detection with the 30 s merge
    tl, events = timeline(window_frame(two))
    assert len(rule_match(tl, KN(2, 3), 0.5, len(events))["det_start"]) == 1
    two = np.zeros(60)
    two[[5, 6, 15, 16]] = 1                 # 48 s apart: two detections
    tl, events = timeline(window_frame(two))
    assert len(rule_match(tl, KN(2, 3), 0.5, len(events))["det_start"]) == 2


def test_flagged_timeline_equals_the_dual_threshold_combined_timeline():
    rng = np.random.default_rng(4)
    tl, _ = timeline(window_frame((rng.random(200) < 0.4).astype(float)))
    index = window_index(tl)
    by_window = persistence_known(index, 0.5, KN(2, 3))
    mine = flagged_timeline(tl, index, by_window)
    per_second = np.full(len(tl.score), np.inf)
    selected = tl.evaluable & (index.second_window >= 0)
    per_second[selected] = by_window[index.second_window[selected]]
    theirs = combined_timeline(tl, per_second)
    assert np.array_equal(mine.score, theirs.score) and np.array_equal(mine.decision_s, theirs.decision_s)


def test_phase2_rule_is_exactly_match():
    rng = np.random.default_rng(5)
    frame = window_frame(rng.normal(size=300))
    tl, events = timeline(smooth_scores(frame, 3), events=[(1, 100, 130), (1, 800, 860)])
    cfg = PostProcessing(3, 12, 30)
    a, b = rule_match(tl, phase2_rule(cfg), 0.2, len(events)), match(tl, 0.2, len(events), 12, 30)
    assert a.keys() == b.keys() and all(np.array_equal(a[k], b[k]) for k in a)


def test_rules_dispatch_to_the_right_score_source():
    by_id = {r.rule_id: r for r in RULE_SETS["C1"]}
    assert by_id["KN1"].source == ("smooth", 1) and by_id["MF2"].source == ("smooth", 1)
    assert by_id["S3"].source == ("smooth", 3) and by_id["CF3"].source == ("channel", 3)
    assert phase2_rule(PostProcessing(7, 24, 30)).source == ("smooth", 7)


# ---- per-channel smoothing -----------------------------------------------------------

def test_channel_first_k1_is_the_maximum_over_scored_channels():
    x = np.array([[1.0, 2.0], [5.0, np.nan], [np.nan, 3.0]])
    out = channel_first_frame(window_frame([9, 9, 9]), x, 1)
    assert out.score.tolist() == [2.0, 5.0, 3.0]


@pytest.mark.parametrize("k", [2, 3, 5])
def test_channel_first_with_one_channel_equals_window_smoothing(k):
    rng = np.random.default_rng(k)
    eligible = rng.random(60) > 0.2
    scores = rng.normal(size=60)
    frame = window_frame(scores, eligible=eligible)
    channels = np.where(eligible, scores, np.nan)[:, None]
    np.testing.assert_allclose(channel_first_frame(frame, channels, k).score, smooth_scores(frame, k).score, atol=1e-12)


def test_channel_first_is_causal():
    rng = np.random.default_rng(6)
    channels = rng.normal(size=(50, 18))
    changed = channels.copy()
    changed[30:] = rng.normal(size=(20, 18))
    frame = window_frame(np.zeros(50))
    a, b = channel_first_frame(frame, channels, 3).score.to_numpy(), channel_first_frame(frame, changed, 3).score.to_numpy()
    assert np.array_equal(a[:30], b[:30]) and not np.array_equal(a[30:], b[30:])


def test_channel_first_needs_persistence_on_the_same_channel():
    channels = np.array([[5.0, 0.0], [0.0, 5.0], [5.0, 0.0], [0.0, 5.0]])
    frame = window_frame(channels.max(axis=1))
    first = channel_first_frame(frame, channels, 2).score.to_numpy()
    after_max = smooth_scores(frame, 2).score.to_numpy()
    assert first[1:].max() == 2.5 and after_max[1:].min() == 5.0


def test_channel_first_excludes_a_channel_not_scored_in_the_current_window():
    channels = np.array([[9.0, 1.0], [np.nan, 1.0]])
    out = channel_first_frame(window_frame([1, 1]), channels, 2).score.to_numpy()
    assert out[1] == 1.0


def test_channel_first_uses_row_alignment_when_rows_are_unsorted():
    frame = window_frame([1, 2, 3])
    channels = np.array([[1.0], [2.0], [3.0]])
    reverse = [2, 1, 0]
    a = channel_first_frame(frame, channels, 2).score.to_numpy()
    b = channel_first_frame(frame.iloc[reverse], channels[reverse], 2).score.to_numpy()
    assert np.array_equal(a, b)


def test_channel_first_keeps_ineligible_window_scores_and_refuses_bad_input():
    channels = np.array([[1.0], [np.nan], [3.0]])
    frame = window_frame([1, 7, 3], eligible=[True, False, True])
    two, three = channel_first_frame(frame, channels, 2).score.to_numpy(), channel_first_frame(frame, channels, 3).score.to_numpy()
    assert two[1] == 7 and two[2] == 3.0 and three[2] == 2.0      # the last k grid slots, as in smooth_scores
    with pytest.raises(ValueError, match="row-aligned"):
        channel_first_frame(window_frame([1, 2]), channels, 2)
    with pytest.raises(ValueError, match="no channel score"):
        channel_first_frame(window_frame([1, 2, 3]), channels, 2)
    gap = window_frame([1, 2, 3]).assign(start_s=[0.0, 6.0, 18.0])
    with pytest.raises(ValueError, match="apart"):
        channel_first_frame(gap, np.array([[1.0], [2.0], [3.0]]), 2)


# ---- loss classification --------------------------------------------------------------

def loss_row(scores, event_list, cfg, threshold, eligible=None):
    frame = window_frame(scores, eligible=eligible)
    ann = annotations_for(frame, event_list)
    raw, events = build_protocol_timeline(smooth_scores(frame, 1), ann, MAJORITY)
    smoothed, _ = build_protocol_timeline(smooth_scores(frame, cfg.smooth), ann, MAJORITY)
    return classify_loss(raw, smoothed, events, cfg, threshold)


def bits_on(n, on, value=1.0):
    x = np.zeros(n)
    x[list(on)] = value
    return x


def test_loss_detected():
    r = loss_row(bits_on(40, [10]), [(1, 66, 72)], PostProcessing(), 0.5).iloc[0]
    assert r.category == "detected" and bool(r.detected)


def test_loss_fragmented():
    r = loss_row(bits_on(40, [10, 12, 14]), [(1, 60, 96)], PostProcessing(1, 18, 0), 0.5).iloc[0]
    assert r.category == "fragmented" and bool(r.s_in) and bool(r.chain_rescue_possible)


def test_loss_removed_by_minimum_duration():
    r = loss_row(bits_on(40, [10]), [(1, 66, 72)], PostProcessing(1, 18, 0), 0.5).iloc[0]
    assert r.category == "removed_by_min_duration" and not r.chain_rescue_possible


def test_loss_two_runs_with_too_little_total_time_is_not_fragmented():
    r = loss_row(bits_on(40, [10, 12]), [(1, 60, 96)], PostProcessing(1, 18, 0), 0.5).iloc[0]
    assert r.category == "removed_by_min_duration"


def test_loss_a_chain_outside_the_event_is_a_flag_not_fragmented():
    r = loss_row(bits_on(40, [10, 12, 14]), [(1, 66, 72)], PostProcessing(1, 18, 0), 0.5).iloc[0]
    assert r.category == "removed_by_min_duration" and bool(r.chain_rescue_possible)


def test_loss_crossing_after_seizure_end_and_double_penalty():
    r = loss_row(bits_on(40, [11, 12], 2.0), [(1, 66, 72)], PostProcessing(3, 0, 0), 1.0).iloc[0]
    assert r.category == "crossing_after_seizure_end" and bool(r.s_late) and not r.r_in
    assert bool(r.late_run_kept) and bool(r.late_false_alarm)


def test_loss_late_crossing_takes_precedence_over_raw_removed():
    x = bits_on(40, [11, 12], 2.0)
    x[10] = 1.2
    r = loss_row(x, [(1, 66, 72)], PostProcessing(3, 0, 0), 1.0).iloc[0]
    assert r.category == "crossing_after_seizure_end" and bool(r.r_in)


def test_loss_late_window_bound_stops_at_the_last_influenced_window():
    late = bits_on(60, [16], 9.0)     # decision 108 is outside [78, 96) for k = 3
    r = loss_row(late, [(1, 66, 72)], PostProcessing(3, 0, 0), 1.0).iloc[0]
    assert not r.s_late and r.category == "raw_never_crossing"


def test_loss_late_window_inside_another_event_is_not_late():
    x = bits_on(40, [11, 12], 2.0)
    r = loss_row(x, [(1, 66, 72), (1, 78, 90)], PostProcessing(3, 0, 0), 1.0)    # covers windows 12 and 13, the only ones at threshold
    first = r[r.start_s == 66].iloc[0]
    assert not first.s_late


def test_loss_raw_crossing_removed_by_smoothing():
    r = loss_row(bits_on(40, [10], 3.0), [(1, 66, 72)], PostProcessing(3, 0, 0), 1.5).iloc[0]
    assert r.category == "raw_crossing_removed_by_smoothing" and bool(r.r_in) and not r.s_in and not r.s_late


def test_loss_raw_never_crossing_has_a_band():
    rng = np.random.default_rng(7)
    x = rng.normal(size=40) * 0.01
    r = loss_row(x, [(1, 66, 72)], PostProcessing(), 1.0).iloc[0]
    assert r.category == "raw_never_crossing" and r.raw_band in (">= p99", "p90-p99", "< p90")


def test_loss_other_is_only_a_raw_crossing_after_the_event():
    r = loss_row(bits_on(40, [11], 3.0), [(1, 66, 72)], PostProcessing(3, 0, 0), 1.5).iloc[0]
    assert r.category == "other" and r.reason == "raw_crossing_after_event_only" and bool(r.r_late) and not r.s_late


def test_loss_excludes_events_with_no_evaluable_second():
    eligible = np.ones(40, bool)
    eligible[[8, 9, 10, 11]] = False
    r = loss_row(np.zeros(40), [(1, 60, 66)], PostProcessing(), 1.0, eligible=eligible)
    assert r.empty


def test_loss_categories_are_exhaustive_exclusive_and_agree_with_match():
    rng = np.random.default_rng(8)
    for k, d in ((1, 0), (1, 24), (3, 12), (7, 24)):
        scores = rng.normal(-0.5, 1, 600)
        starts = np.arange(30, 3400, 180)
        ev = [(1, int(s), int(s + rng.integers(4, 90))) for s in starts]
        out = loss_row(scores, ev, PostProcessing(k, d, 30), 0.7)
        assert len(out) == len(ev) and out.category.isin(rules.LOSS_CATEGORIES).all()
        frame = window_frame(scores)
        tl, events = build_protocol_timeline(smooth_scores(frame, k), annotations_for(frame, ev), MAJORITY)
        m = match(tl, 0.7, len(events), d, 30)
        assert (out.category == "detected").to_numpy().tolist() == m["event_detected"][out.event_row.to_numpy()].tolist()
        if k == 1:
            assert not out.category.isin(["raw_crossing_removed_by_smoothing", "other"]).any()


# ---- synthetic cohort ----------------------------------------------------------------

N_SECONDS = 900


def make_data(seed=0, n_patients=15):
    rng = np.random.default_rng(seed)
    frames, channels, annotations = [], [], {}
    for i in range(n_patients):
        sid = 10 + i
        ann = np.zeros((3, N_SECONDS))
        short, long = (150 + 7 * i, 180 + 7 * i), (500 + 5 * i, 590 + 5 * i)
        for a, b in (short, long):
            ann[:, a:b] = 1
        annotations[sid] = ann
        start = np.arange(0, N_SECONDS - 11, 6.0)
        end = start + 12
        overlap = lambda r: (start < r[1]) & (end > r[0])           # noqa: E731
        in_short, in_long = overlap(short), overlap(long)
        ch = rng.normal(-1, 0.4, (len(start), 18))
        ch[:, 2] += 3 * in_long + 2.2 * in_short
        a1 = rng.normal(-2, 0.5, len(start)) + 4 * in_long + (3 if i % 2 else 0) * in_short
        frames.append(pd.DataFrame({"subject_id": sid, "start_s": start, "end_s": end, "label": (in_short | in_long).astype(np.int8),
                                    "eligible": True, "fold": i % 5, "A1": a1, "C1": ch.max(axis=1)}))
        channels.append(ch)
    df = pd.concat(frames, ignore_index=True).sort_values(["subject_id", "start_s"]).reset_index(drop=True)
    return df[KEY_COLUMNS + ["A1", "C1"]], np.concatenate(channels), annotations


@pytest.fixture(scope="module")
def data():
    return make_data()


class FakeGuard(sf.ResourceGuard):
    def __init__(self, path, free=100 * GIB, swap=0, others=(), stop_after=None):
        super().__init__(path)
        self.free, self.swap, self.others, self.stop_after, self.calls = free, swap, list(others), stop_after, 0

    def free_bytes(self):
        return self.free

    def swap_bytes(self):
        return self.swap

    def other_jobs(self):
        return self.others

    def check(self):
        self.calls += 1
        if self.stop_after is not None and self.calls > self.stop_after:
            raise sf.ResourceStop("test stop")
        super().check()


def write_phase2(root, df, annotations):
    (root / "froc").mkdir(parents=True)
    selected, comparison = [], []
    for arm in sf.ARMS:
        pred = sf.margin_frame(df, arm)
        rows = run_model(pred, annotations, [MAJORITY], list(SMALL_CONFIGS), (1.0,))["selected"]
        selected += [{"model": arm, "feature_set": FEATURE_SET_NAME, **r} for r in rows]
        a = {r["fold"]: (PostProcessing(r["smooth"], r["min_duration_s"], r["merge_gap_s"]), r["threshold"])
             for r in rows if r["method"] == sf.METHOD}
        t = arm_tables(pred, annotations, MAJORITY, a)
        comparison.append(comparison_row(arm, "A0", False, "majority", 1.0, t, t, n_boot=2))
    pd.DataFrame(selected).to_csv(root / "froc" / "selected.csv", index=False)
    pd.DataFrame(comparison).to_csv(root / "comparison.csv", index=False)


@pytest.fixture(scope="module")
def phase2(data, tmp_path_factory):
    root = tmp_path_factory.mktemp("phase2")
    write_phase2(root, data[0], data[2])
    return root


def stage(name, data, phase2_dir, out, guard=None, spec=SPEC, **kw):
    df, channels, annotations = data
    return sp.run_stage(name, df, channels, annotations, spec, out, phase2_dir, guard or FakeGuard(out), HASHES, n_jobs=1, phase2_spec=PHASE2_SPEC, **kw)


@pytest.fixture(scope="module")
def complete_run(data, phase2, tmp_path_factory):
    out = tmp_path_factory.mktemp("complete")
    assert stage("gate", data, phase2, out) == "gate_passed"
    assert stage("loss", data, phase2, out) == "loss_complete"
    assert stage("experiment", data, phase2, out) == "complete"
    return out


# ---- selection without the held-out fold ----------------------------------------------

def fake_entry(sensitivity, short, fa=0.9):
    return {"sensitivity": sensitivity, "short_sensitivity": short, "fa_per_h": fa, "threshold": 1.0}


R = [Rule(f"r{i}", K_OF_N, k=2, n=3) for i in range(3)]


def test_choose_rule_falls_back_when_nothing_beats_r0_on_short():
    reference = fake_entry(0.5, 0.2)
    assert sp.choose_rule([(0, R[0], fake_entry(0.5, 0.2)), (1, R[1], fake_entry(0.6, 0.1))], reference, -0.02) is None


def test_choose_rule_enforces_overall_non_inferiority():
    reference = fake_entry(0.5, 0.2)
    assert sp.choose_rule([(0, R[0], fake_entry(0.47, 0.9))], reference, -0.02) is None
    assert sp.choose_rule([(0, R[0], fake_entry(0.48, 0.3))], reference, -0.02)[0] == 0


def test_choose_rule_tie_breaks_on_fa_then_overall_then_order():
    reference = fake_entry(0.5, 0.2)
    pick = lambda c: sp.choose_rule(c, reference, -0.02)[0]        # noqa: E731
    assert pick([(0, R[0], fake_entry(0.5, 0.4, 0.9)), (1, R[1], fake_entry(0.5, 0.4, 0.8))]) == 1
    assert pick([(0, R[0], fake_entry(0.5, 0.4)), (1, R[1], fake_entry(0.6, 0.4))]) == 1
    assert pick([(1, R[1], fake_entry(0.5, 0.4)), (0, R[0], fake_entry(0.5, 0.4))]) == 0


def select(data, outer=2, arm="C1"):
    df, channels, annotations = data
    return sp.select_outer(sf.margin_frame(df, arm), channels if arm == "C1" else None, annotations, MAJORITY, outer, RULE_SETS[arm], SPEC)


def mutated(data, fold):
    df, channels, annotations = data
    rng = np.random.default_rng(99)
    d = df.copy()
    rows = (d.fold == fold).to_numpy()
    d.loc[rows, "C1"] = rng.normal(5, 3, rows.sum())
    d.loc[rows, "A1"] = rng.normal(5, 3, rows.sum())
    d.loc[rows, "label"] = 1 - d.loc[rows, "label"]
    c = channels.copy()
    c[rows] = rng.normal(5, 3, (rows.sum(), c.shape[1]))
    a = {s: x.copy() for s, x in annotations.items()}
    for s in d.subject_id[rows].unique():
        a[int(s)][:] = 1 - a[int(s)]
    return d, c, a


def test_held_out_fold_labels_scores_and_channels_cannot_change_its_selection(data):
    assert json.dumps(select(data), sort_keys=True) == json.dumps(select(mutated(data, 2)), sort_keys=True)


def test_mutating_another_fold_does_change_the_selection(data):
    assert json.dumps(select(data), sort_keys=True) != json.dumps(select(mutated(data, 3)), sort_keys=True)


def test_r0_never_receives_a_held_out_row(data, monkeypatch):
    seen = []
    original = sf.select_scored

    def spy(pred, *args, **kw):
        seen.append(set(pred.fold.unique()))
        return original(pred, *args, **kw)

    monkeypatch.setattr(sp.sf, "select_scored", spy)
    select(data, outer=1)
    assert seen and all(1 not in s for s in seen)


def test_selection_reports_all_rules_families_and_a_consistent_ladder(data):
    chosen = select(data)["1.0"]
    assert set(chosen["rules"]) == {r.rule_id for r in RULE_SETS["C1"]}
    assert set(chosen["families"]) == set(rules.FAMILIES)
    for entry in [chosen["r0_clean"], chosen["procedure"], *chosen["rules"].values()]:
        assert len(entry["ladder"]) == 13 and all(a >= b for a, b in zip(entry["ladder"], entry["ladder"][1:]))
        assert entry["ladder"][8] == entry["threshold"]


def test_a1_selection_has_no_channel_rules(data):
    chosen = select(data, arm="A1")["1.0"]
    assert len(chosen["rules"]) == 8 and rules.CHANNEL_FIRST not in chosen["families"]


def test_rule_curve_equals_the_phase2_counts(data):
    df, _, annotations = data
    pred = sf.margin_frame(df, "C1")
    timelines, events = protocol_timelines(pred, annotations, MAJORITY, {3})
    tl = timelines[3]
    rule = phase2_rule(PostProcessing(3, 12, 30))
    curve = sp.rule_curve(tl, events, rule, [0.0, 1.0], MAJORITY)
    for i, t in enumerate((0.0, 1.0)):
        direct = protocol_fold_counts(tl, events, match(tl, t, len(events), 12, 30)).sum()
        for column in ("n_detected", "n_false_alarms", "hours", "n_events", "n_false_alarms_lenient", "hours_agreed"):
            assert curve.loc[i, column] == direct[column]
    assert curve.n_events_short.iloc[0] == 15


# ---- held-out tables ------------------------------------------------------------------

def test_rule_tables_equal_the_phase2_tables_for_a_phase2_rule(data):
    df, _, annotations = data
    pred = sf.margin_frame(df, "C1")
    assignment = {f: (PostProcessing(3, 12, 30), 0.5) for f in range(5)}
    timelines, events = protocol_timelines(pred, annotations, MAJORITY, {3})
    theirs = sf.timeline_tables(timelines, events, assignment, MAJORITY)
    mine = sp.rule_tables({("smooth", 3): timelines[3]}, events, {f: (phase2_rule(c), t) for f, (c, t) in assignment.items()}, MAJORITY)
    assert mine["pooled"] == theirs["pooled"]
    pd.testing.assert_frame_equal(mine["table"], theirs["table"])
    pd.testing.assert_frame_equal(mine["events"].reset_index(drop=True), theirs["events"].reset_index(drop=True))
    common = ["subject_id", "fold", "n_events", "n_detected", "n_false_alarms", "n_false_alarms_protocol", "hours_protocol"]
    pd.testing.assert_frame_equal(mine["patients"][common], theirs["patients"][common])


def test_ladder_holds_the_targets_and_is_thirteen_rungs():
    assert len(sp.LADDER) == 13 and sp.LADDER[0] == 0.25 and sp.LADDER[-1] == 2.0
    assert sp.LADDER[4] == 0.5 and sp.LADDER[8] == 1.0


def test_matched_fa_of_a_method_against_itself_is_exactly_zero(data):
    df, _, annotations = data
    pred = sf.margin_frame(df, "C1")
    timelines, events = protocol_timelines(pred, annotations, MAJORITY, {1})
    source = {("smooth", 1): timelines[1]}
    rule = phase2_rule(PostProcessing())
    entries = {f: (rule, [3.0 - 0.1 * i for i in range(13)]) for f in range(5)}
    subjects = np.sort(df.subject_id.unique())
    curve = sp.ladder_curve(source, events, entries, MAJORITY, subjects, 13)
    rows = sp.matched_rows({"m": curve, "r": curve}, "r", -8, 1.0, 20, 0)
    assert len(rows) == 3
    for r in rows:
        if np.isfinite(r["d_sensitivity_short"]):
            assert r["d_sensitivity_short"] == 0 and r["d_sensitivity_short_ci_low"] == 0


@pytest.mark.parametrize("gain,ci,fa,matched,overall,expected", [
    (0.03, 0.001, 1.10, 0.001, -0.02, True), (0.0299, 0.001, 1.0, 0.1, 0.0, False), (0.05, 0.0, 1.0, 0.1, 0.0, False),
    (0.05, 0.01, 1.11, 0.1, 0.0, False), (0.05, 0.01, 1.0, 0.0, 0.0, False), (0.05, 0.01, 1.0, 0.1, -0.021, False)])
def test_primary_success_requires_every_criterion(gain, ci, fa, matched, overall, expected):
    assert sp.primary_success(gain, ci, fa, matched, overall, SPEC) is expected


def test_robust_label():
    assert sp.robust_label(0.01, [0, 0, 0.1, -1, -1]) == "robust"
    assert sp.robust_label(0.0, [1, 1, 1, 1, 1]) == "fragile"
    assert sp.robust_label(0.1, [0.1, 0.1, -1, -1, -1]) == "fragile"


# ---- input and output safeguards -----------------------------------------------------

def test_channel_loader_realigns_by_key_and_refuses_a_wrong_hash(tmp_path):
    (tmp_path / "predictions").mkdir()
    rows = pd.DataFrame({"subject_id": [2, 1, 1], "start_s": [0.0, 6.0, 0.0]})
    rows.to_parquet(tmp_path / "predictions" / f"predictions_C1_{FEATURE_SET_NAME}.parquet")
    np.save(tmp_path / "predictions" / sp.CHANNEL_SCORES_NAME, np.array([[20.0], [12.0], [10.0]]))
    df = rows.sort_values(["subject_id", "start_s"]).reset_index(drop=True)
    channels, sha = sp.load_channel_scores(df, tmp_path, expected=None)
    assert channels.ravel().tolist() == [10.0, 12.0, 20.0] and len(sha) == 64
    with pytest.raises(SystemExit, match="SHA-256"):
        sp.load_channel_scores(df, tmp_path)


def test_pinned_inputs_are_phase2_only():
    assert sp.CHANNEL_SHA256 == "fe875e7ca8dfd6d79e9bcf9baa45020a9befe0f0d0b651b1c9e35ff86eb6941f"
    assert sp.PHASE2_DIR.name == "phase2" and "hp_pilot" not in str(sp.PHASE2_DIR) and "fusion" not in str(sp.PHASE2_DIR)


def test_output_directory_is_restricted():
    sp.check_out_dir(sp.RESULTS_DIR / "short_postprocess")
    sp.check_out_dir(sp.RESULTS_DIR / "short_postprocess_rerun")
    for bad in ("phase2", "short_fusion", "."):
        with pytest.raises(SystemExit):
            sp.check_out_dir(sp.RESULTS_DIR / bad)


def test_cli_refuses_without_confirmation(monkeypatch):
    monkeypatch.setattr("sys.argv", ["short_postprocess"])
    monkeypatch.setattr(sp.sf, "load_inputs", lambda *a, **k: pytest.fail("real data was read"))
    with pytest.raises(SystemExit, match="confirm-real-data"):
        sp.main()


def test_stages_cannot_be_skipped(data, phase2, tmp_path):
    with pytest.raises(SystemExit, match="stage gate first"):
        stage("loss", data, phase2, tmp_path / "a")
    out = tmp_path / "b"
    assert stage("gate", data, phase2, out) == "gate_passed"
    with pytest.raises(SystemExit, match="stage loss first"):
        stage("experiment", data, phase2, out)


def test_gate_stage_writes_only_gate_outputs_and_labels_them(data, phase2, tmp_path):
    out = tmp_path / "g"
    assert stage("gate", data, phase2, out) == "gate_passed"
    check = pd.read_csv(out / "reproduction_check.csv")
    assert check.passed.all() and {"selection", "metric", "harness_metric", "harness_patient_table", "harness_event_table", "channel"} <= set(check.kind)
    assert check.stage.str.contains("NOT strictly nested").all()
    assert not (out / "loss_table.csv").exists() and not (out / "comparison.csv").exists() and not (out / "selected.csv").exists()
    manifest = json.loads((out / "run_manifest.json").read_text())
    assert manifest["status"] == "gate_passed" and "NOT strictly nested" in manifest["label"]
    assert manifest["rules_sha256"] == rules.FROZEN_RULES_SHA256
    assert {"elapsed_s", "min_free_gib", "peak_swap_gib", "peak_process_tree_rss_gib"} <= set(manifest["resources"])


def test_gate_fails_on_a_tampered_phase2_threshold(data, phase2, tmp_path):
    bad = tmp_path / "bad"
    (bad / "froc").mkdir(parents=True)
    selected = pd.read_csv(phase2 / "froc" / "selected.csv")
    selected.loc[selected.index[0], "threshold"] += 1e-3
    selected.to_csv(bad / "froc" / "selected.csv", index=False)
    (bad / "comparison.csv").write_bytes((phase2 / "comparison.csv").read_bytes())
    out = tmp_path / "o"
    with pytest.raises(sp.GateFailed):
        stage("gate", data, bad, out)
    assert json.loads((out / "run_manifest.json").read_text())["status"] == "gate_failed"
    assert not (out / "loss_table.csv").exists()


def test_gate_fails_on_a_tampered_phase2_metric(data, phase2, tmp_path):
    bad = tmp_path / "bad"
    (bad / "froc").mkdir(parents=True)
    (bad / "froc" / "selected.csv").write_bytes((phase2 / "froc" / "selected.csv").read_bytes())
    metrics = pd.read_csv(phase2 / "comparison.csv")
    metrics.loc[metrics.index[0], "sensitivity_short_arm"] += 0.01
    metrics.to_csv(bad / "comparison.csv", index=False)
    with pytest.raises(sp.GateFailed):
        stage("gate", data, bad, tmp_path / "o")


def test_gate_fails_when_channel_scores_do_not_give_the_c1_score(data, phase2, tmp_path):
    df, channels, annotations = data
    changed = channels.copy()
    changed[10, :] += 0.5
    with pytest.raises(sp.GateFailed):
        stage("gate", (df, changed, annotations), phase2, tmp_path / "o")


@pytest.mark.parametrize("kw,reason", [({"swap": 7 * GIB}, "swap"), ({"others": ["python -m modeling.x"]}, "another modeling job"), ({"free": int(1.8 * GIB)}, "start level")])
def test_resource_safeguards_stop_before_any_work(data, phase2, tmp_path, kw, reason):
    out = tmp_path / "o"
    assert stage("gate", data, phase2, out, guard=FakeGuard(out, **kw)) == "stopped"
    assert not (out / "reproduction_check.csv").exists()
    assert reason in json.loads((out / "run_manifest.json").read_text())["stopped_by"]


def test_run_refuses_too_many_workers_and_changed_rules(data, phase2, tmp_path, monkeypatch):
    df, channels, annotations = data
    with pytest.raises(SystemExit, match="workers"):
        sp.run_stage("gate", df, channels, annotations, SPEC, tmp_path, phase2, FakeGuard(tmp_path), HASHES, n_jobs=4)
    monkeypatch.setattr(sp, "FROZEN_RULES_SHA256", "0" * 64)
    with pytest.raises(SystemExit, match="rule sets changed"):
        stage("gate", data, phase2, tmp_path / "x")


def test_a_changed_specification_cannot_reuse_a_checkpoint(data, phase2, tmp_path):
    out = tmp_path / "o"
    assert stage("gate", data, phase2, out) == "gate_passed"
    with pytest.raises(SystemExit, match="another specification"):
        stage("gate", data, phase2, out, spec=sp.Spec(protocols=("majority",), fa_targets=(1.0,), r0_configs=SMALL_CONFIGS, n_boot=31, top_k_short=2))


# ---- complete synthetic run -----------------------------------------------------------

def test_complete_run_writes_every_planned_table(complete_run):
    for name in ("reproduction_check.csv", "loss_table.csv", "loss_events.csv", "selected.csv", "comparison.csv", "matched_fa.csv",
                 "duration_bins.csv", "per_fold.csv", "per_patient.csv", "patient_influence.csv", "summary.md", "run_manifest.json", "run.log"):
        assert (complete_run / name).exists(), name
    assert json.loads((complete_run / "run_manifest.json").read_text())["status"] == "complete"


def test_every_output_carries_the_exploratory_label(complete_run):
    assert "NOT strictly nested" in (complete_run / "summary.md").read_text()
    for name in ("loss_table.csv", "loss_events.csv", "selected.csv", "comparison.csv", "matched_fa.csv", "duration_bins.csv", "per_fold.csv"):
        assert pd.read_csv(complete_run / name).stage.str.contains("NOT strictly nested").all(), name


def test_there_is_one_primary_row_on_c1_majority_one_fa(complete_run):
    c = pd.read_csv(complete_run / "comparison.csv")
    p = c[c.primary == True]                                          # noqa: E712
    assert len(p) == 1 and p.iloc[0].arm == "procedure" and p.iloc[0].reference == "R0_clean" and p.iloc[0].data_arm == "C1"
    assert p.iloc[0].protocol == "majority" and p.iloc[0].fa_target == 1.0 and p.iloc[0].analysis == sp.ALL_PATIENTS
    assert p.iloc[0].robustness in ("robust", "fragile") and not c[c.primary != True].success.notna().any()      # noqa: E712


def test_all_rules_families_and_committed_phase2_are_reported(complete_run):
    c = pd.read_csv(complete_run / "comparison.csv")
    everyone = c[c.analysis == sp.ALL_PATIENTS]
    for arm, expected in (("A1", RULE_SETS["A1"]), ("C1", RULE_SETS["C1"])):
        methods = set(everyone[everyone.data_arm == arm].arm)
        assert {r.rule_id for r in expected} <= methods and {"procedure", "R0_committed", "family_k_of_n", "family_merge_first", "family_short_smoothing"} <= methods
    assert "family_channel_first" in set(everyone[everyone.data_arm == "C1"].arm) and "family_channel_first" not in set(everyone[everyone.data_arm == "A1"].arm)
    assert (everyone.reference == "R0_clean").all()


def test_patient_16_analyses_and_influence_are_reported(complete_run):
    c = pd.read_csv(complete_run / "comparison.csv", dtype={"excluded_patients": str})
    for analysis in (sp.EXCLUDE_EVAL, sp.EXCLUDE_SELECTION):
        part = c[(c.analysis == analysis) & (c.data_arm == "C1") & (c.arm == "procedure")]
        assert len(part) == 1 and part.iloc[0].excluded_patients == "16" and bool(part.iloc[0].post_hoc)
    assert len(c[(c.analysis == sp.EXCLUDE_TOP) & (c.arm == "procedure")]) == 2
    influence = pd.read_csv(complete_run / "patient_influence.csv")
    assert 16 in set(influence.left_out)


def test_duration_scopes_and_counts_only_rule(complete_run):
    d = pd.read_csv(complete_run / "duration_bins.csv")
    assert {"all", "<60 s", "<24 s", ">=60 s", "<12 s", "12-30 s", "30-60 s", "60-120 s", ">=120 s"} <= set(d.scope)
    small = d[d.n_events < 30]
    assert small.counts_only.all() and small.d_sensitivity_ci_low.isna().all()


def test_per_fold_has_rule_fallback_and_leave_fold_out(complete_run):
    f = pd.read_csv(complete_run / "per_fold.csv")
    part = f[(f.method == "procedure") & (f.data_arm == "C1")]
    assert sorted(part.fold) == [0, 1, 2, 3, 4] and {"rule", "threshold", "fallback_to_r0", "leave_fold_out_d_short", "fa_per_h", "fa_per_h_ref"} <= set(f.columns)


def test_loss_table_covers_every_category_and_both_arms(complete_run):
    t = pd.read_csv(complete_run / "loss_table.csv")
    assert set(t.category) == set(rules.LOSS_CATEGORIES) and set(t.arm) == {"A1", "C1"} and "<60 s" in set(t.scope)
    e = pd.read_csv(complete_run / "loss_events.csv", dtype={"reason": str})
    assert set(e.category) <= set(rules.LOSS_CATEGORIES)


def test_matched_fa_covers_the_procedure_and_every_family(complete_run):
    m = pd.read_csv(complete_run / "matched_fa.csv")
    part = m[m.data_arm == "C1"]
    assert {"procedure", "family_k_of_n", "family_merge_first", "family_short_smoothing", "family_channel_first"} == set(part.method)
    assert {"lowest_realised", "1", "0.5"} == set(part.fa_point.astype(str)) and (part.reference == "R0_clean").all()


def test_a_finished_run_cannot_be_overwritten_and_a_stopped_run_resumes(data, phase2, complete_run, tmp_path):
    with pytest.raises(SystemExit, match="complete run"):
        stage("gate", data, phase2, complete_run)
    out = tmp_path / "resume"
    assert stage("gate", data, phase2, out) == "gate_passed"
    assert stage("loss", data, phase2, out) == "loss_complete"
    assert stage("experiment", data, phase2, out, guard=FakeGuard(out, stop_after=6)) == "stopped"
    assert stage("experiment", data, phase2, out) == "complete"
    assert "already checkpointed" in (out / "run.log").read_text()
