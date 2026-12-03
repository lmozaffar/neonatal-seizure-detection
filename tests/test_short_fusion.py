"""Synthetic-data tests of modeling.short_fusion. No real predictions, annotations or EEG are read."""

import json
import time

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

import modeling.short_fusion as sf
from modeling.dual_threshold import paired_bootstrap
from modeling.ensemble import KEY_COLUMNS, fit_normalizers as ensemble_normalizers
from modeling.events import PostProcessing, Timeline
from modeling.phase1_froc import protocol_timelines, run_model
from modeling.phase2_evaluate import arm_tables, comparison_row
from modeling.phase2_features import FEATURE_SET_NAME
from modeling.protocols import MAJORITY, PUBLISHED, protocol_fold_counts, protocol_metrics

CONFIGS = (PostProcessing(), PostProcessing(1, 12, 0), PostProcessing(3, 0, 30), PostProcessing(3, 12, 6))
SPEC = sf.Spec(configs=CONFIGS, protocols=("majority",), fa_targets=(1.0,),
               two_gate_quantiles=tuple((1 - np.geomspace(0.3, 1e-3, 8)).tolist()), steps=(-2, -1, 0, 1, 2), n_boot=40,
               excluded_patient=16, top_k_short=2)
HASHES = {"A1": "a" * 64, "C1": "c" * 64}
N_SECONDS = 1200
GIB = 1024 ** 3


# ---- synthetic data -----------------------------------------------------------------

def make_data(seed=0, n_patients=15):
    """5 folds; each patient has one 30 s and one 90 s seizure. Short seizures are visible to only one arm."""
    rng = np.random.default_rng(seed)
    frames, annotations = [], {}
    for i in range(n_patients):
        sid = 10 + i
        ann = np.zeros((3, N_SECONDS))
        short, long = (200 + 7 * i, 230 + 7 * i), (700 + 5 * i, 790 + 5 * i)
        for a, b in (short, long):
            ann[:, a:b] = 1
        if i % 3 == 0:
            ann[0, 1000:1030] = 1                                  # one expert only: ambiguous under every protocol
        annotations[sid] = ann
        start = np.arange(0, N_SECONDS - 11, 6.0)
        end = start + 12
        overlaps = lambda r: (start < r[1]) & (end > r[0])         # noqa: E731
        in_short, in_long = overlaps(short), overlaps(long)
        a1 = rng.normal(-2, 0.5, len(start)) + 4 * in_long + (4 if i % 2 else 0) * in_short
        c1 = rng.normal(-1, 0.4, len(start)) + 3 * in_long + (0 if i % 2 else 3) * in_short
        frames.append(pd.DataFrame({"subject_id": sid, "start_s": start, "end_s": end,
                                    "label": (in_short | in_long).astype(np.int8), "eligible": True, "A1": a1, "C1": c1,
                                    "fold": i % 5}))
    df = pd.concat(frames, ignore_index=True).sort_values(["subject_id", "start_s"]).reset_index(drop=True)
    df.loc[df.index[50], "eligible"] = False
    df.loc[df.index[120:123], "label"] = -1
    return df[KEY_COLUMNS + ["A1", "C1"]], annotations


@pytest.fixture(scope="module")
def data():
    return make_data()


class FakeGuard(sf.ResourceGuard):
    """Plenty of disk, no swap, no other jobs; `stop_after` makes check() stop after that many calls."""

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


def write_phase2(root, df, annotations, spec=SPEC):
    """A Phase 2 directory whose selected.csv and comparison.csv are what the real pipeline would produce here."""
    (root / "froc").mkdir(parents=True)
    (root / "predictions").mkdir()
    protocols = [sf.PROTOCOLS[p] for p in spec.protocols]
    selected, comparison = [], []
    for arm in sf.ARMS:
        pred = sf.margin_frame(df, arm)
        pred.to_parquet(root / "predictions" / f"predictions_{arm}_{FEATURE_SET_NAME}.parquet")
        rows = run_model(pred, annotations, protocols, list(spec.configs), spec.fa_targets)["selected"]
        selected += [{"model": arm, "feature_set": FEATURE_SET_NAME, **r} for r in rows]
        for protocol in protocols:
            for target in spec.fa_targets:
                a = {r["fold"]: (PostProcessing(r["smooth"], r["min_duration_s"], r["merge_gap_s"]), r["threshold"])
                     for r in rows if r["method"] == sf.METHOD and r["protocol"] == protocol.name and r["fa_target"] == target}
                t = arm_tables(pred, annotations, protocol, a)
                comparison.append(comparison_row(arm, "A0", False, protocol.name, target, t, t, n_boot=2))
    pd.DataFrame(selected).to_csv(root / "froc" / "selected.csv", index=False)
    pd.DataFrame(comparison).to_csv(root / "comparison.csv", index=False)


@pytest.fixture(scope="module")
def phase2(data, tmp_path_factory):
    root = tmp_path_factory.mktemp("phase2")
    write_phase2(root, *data)
    return root


def run(df, annotations, phase2_dir, out_dir, guard=None, spec=SPEC, **kw):
    return sf.run_experiment(df, annotations, spec, out_dir, phase2_dir, guard or FakeGuard(out_dir), HASHES, n_jobs=1, **kw)


@pytest.fixture(scope="module")
def complete_run(data, phase2, tmp_path_factory):
    out = tmp_path_factory.mktemp("complete")
    assert run(*data, phase2, out) == "complete"
    return out


# ---- fusion methods and margin handling ---------------------------------------------

def frame(a1, c1, fold=None, label=None):
    n = len(a1)
    return pd.DataFrame({"subject_id": 1, "start_s": np.arange(n) * 6.0, "end_s": np.arange(n) * 6.0 + 12,
                         "label": np.zeros(n, int) if label is None else label, "eligible": True,
                         "fold": np.zeros(n, int) if fold is None else fold, "A1": a1, "C1": c1})


def test_f2_is_the_larger_of_the_two_reference_percentiles():
    norm = {"A1": {"reference": np.array([0.0, 1.0, 2.0, 3.0])}, "C1": {"reference": np.array([10.0, 20.0, 30.0, 40.0])}}
    scores = sf.fuse(frame([1.5, -1.0, 9.0], [10.0, 35.0, 5.0]), norm, "F2")
    np.testing.assert_allclose(scores, [0.5, 0.75, 1.0])


def test_f2_keeps_a_seizure_only_one_arm_sees():
    norm = {"A1": {"reference": np.arange(100.0)}, "C1": {"reference": np.arange(100.0)}}
    one_arm = frame([99.0], [0.0])
    assert sf.fuse(one_arm, norm, "F2")[0] == 1.0                   # a mean of the ranks would be about 0.5


def test_f2_ignores_any_monotone_rescaling_of_a_margin(data):
    df, _ = data
    fold = df.fold.to_numpy()
    base = sf.fuse(df, sf.fit_normalizers(df, fold != 0), "F2")
    moved = df.assign(A1=np.exp(df.A1), C1=5 * df.C1 + 3)
    np.testing.assert_allclose(sf.fuse(moved, sf.fit_normalizers(moved, fold != 0), "F2"), base)


def test_f1_is_the_mean_of_platt_probabilities():
    norm = {"A1": {"a": 2.0, "b": -1.0}, "C1": {"a": 1.0, "b": 0.0}}
    p = lambda z: 1 / (1 + np.exp(-z))                              # noqa: E731
    np.testing.assert_allclose(sf.fuse(frame([0.5, -3.0], [2.0, 4.0]), norm, "F1"),
                               [(p(0.0) + p(2.0)) / 2, (p(-7.0) + p(4.0)) / 2])


def test_platt_is_fit_on_the_raw_margin_and_matches_the_ensemble_svc_path(data):
    df, _ = data
    fit = df.fold.to_numpy() != 0
    ours = sf.fit_normalizers(df, fit)["A1"]
    theirs = ensemble_normalizers(df.assign(SVC=df.A1), fit, models=("SVC",))["SVC"]
    assert ours["a"] == theirs["a"] and ours["b"] == theirs["b"]
    np.testing.assert_array_equal(ours["reference"], theirs["reference"])
    train = fit & df.eligible.to_numpy(bool) & df.label.isin([0, 1]).to_numpy()
    direct = LogisticRegression(C=1e6, max_iter=1000).fit(df.A1.to_numpy()[train, None], df.label.to_numpy()[train])
    assert ours["a"] == pytest.approx(direct.coef_[0, 0])


def test_margins_outside_zero_one_are_not_logit_transformed_or_clipped():
    df = frame(np.r_[np.full(20, -30.0), np.full(20, 30.0)], np.r_[np.full(20, -8.0), np.full(20, 8.0)], label=np.r_[np.zeros(20, int), np.ones(20, int)])
    norm = sf.fit_normalizers(df, np.ones(40, bool))
    assert norm["A1"]["reference"][0] == -30.0 and norm["A1"]["reference"][-1] == 30.0        # a logit or clip would change these
    assert norm["A1"]["a"] > 0 and np.isfinite(sf.fuse(df, norm, "F1")).all()


def test_fuse_rejects_f3_and_unknown_methods(data):
    df, _ = data
    norm = sf.fit_normalizers(df, np.ones(len(df), bool))
    for method in ("F3", "max"):
        with pytest.raises(ValueError):
            sf.fuse(df, norm, method)


def test_roles_are_pre_specified():
    assert sf.METHODS == {"F2": "primary", "F1": "secondary", "F3": "exploratory"}
    assert sf.PRIMARY_METHOD == "F2" and sf.PRIMARY_REFERENCE == "C1"


def test_stage_1_is_labelled_cross_fitted_and_not_strictly_nested():
    for text in (sf.STAGE_1_LABEL, sf.__doc__):
        assert "cross-fitted" in text.lower().replace("cross fitted", "cross-fitted")
    assert "NOT strictly nested" in sf.STAGE_1_LABEL and "NOT STRICTLY NESTED" in sf.__doc__
    assert "exploratory" in sf.STAGE_1_LABEL


# ---- patient separation --------------------------------------------------------------

def spoiled(df, fold):
    """Destroys one fold's scores and labels."""
    out = df.copy()
    rows = out.fold == fold
    out.loc[rows, ["A1", "C1"]] = out.loc[rows, ["A1", "C1"]] * -50 + 1e4
    out.loc[rows, "label"] = 1 - out.loc[rows, "label"].clip(0, 1)
    return out


def test_normalizers_use_only_the_masked_rows(data):
    df, _ = data
    mask = df.fold.to_numpy() != 2
    a, b = sf.fit_normalizers(df, mask), sf.fit_normalizers(spoiled(df, 2), mask)
    assert a["C1"]["a"] == b["C1"]["a"]
    np.testing.assert_array_equal(a["A1"]["reference"], b["A1"]["reference"])


@pytest.mark.parametrize("method", ["F1", "F2"])
def test_nested_scores_of_selection_folds_ignore_the_held_out_fold(data, method):
    df, _ = data
    a, b = sf.nested_scores(df, method, 3), sf.nested_scores(spoiled(df, 3), method, 3)
    keep = df.fold.to_numpy() != 3
    np.testing.assert_array_equal(a[keep], b[keep])


@pytest.mark.parametrize("method", ["F1", "F2"])
def test_a_selection_fold_is_normalised_without_itself(data, method):
    df, _ = data
    a, b = sf.nested_scores(df, method, 0), sf.nested_scores(spoiled(df, 1), method, 0)
    rows = df.fold.to_numpy() == 1
    unspoiled_input = df[rows]
    fit = ~np.isin(df.fold.to_numpy(), [0, 1])
    np.testing.assert_array_equal(a[rows], sf.fuse(unspoiled_input, sf.fit_normalizers(df, fit), method))
    np.testing.assert_array_equal(b[rows], sf.fuse(spoiled(df, 1)[rows], sf.fit_normalizers(df, fit), method))
    other = df.fold.to_numpy() == 2
    assert not np.array_equal(a[other], b[other])                    # fold 1 does normalise fold 2 here


def test_held_out_fold_is_normalised_on_the_four_selection_folds_only(data):
    df, _ = data
    rows = df.fold.to_numpy() == 4
    composite = sf.held_out_frame(df, "F2").score.to_numpy()[rows]
    np.testing.assert_array_equal(composite, sf.nested_scores(df, "F2", 4)[rows])
    expected = sf.fuse(df[rows], sf.fit_normalizers(spoiled(df, 4), df.fold.to_numpy() != 4), "F2")
    np.testing.assert_array_equal(composite, expected)


def _annotations_without_fold(annotations, df, fold):
    return {s: (np.zeros_like(a) if df.fold[df.subject_id == s].iloc[0] == fold else a) for s, a in annotations.items()}


@pytest.mark.parametrize("protocol", [MAJORITY, PUBLISHED])
def test_scored_selection_ignores_the_held_out_folds_scores_and_labels(data, protocol):
    df, annotations = data
    def select(d, ann):
        pred = d[KEY_COLUMNS].assign(score=sf.nested_scores(d, "F2", 1))
        return sf.select_scored(pred, ann, protocol, 1, CONFIGS, (1.0, 0.5))
    assert select(df, annotations) == select(spoiled(df, 1), _annotations_without_fold(annotations, df, 1))


def test_scored_threshold_grid_contains_no_held_out_values(data):
    df, annotations = data
    pred = df[KEY_COLUMNS].assign(score=sf.nested_scores(df, "F2", 1))
    pred.loc[pred.fold == 1, "score"] = 123.0                        # impossible for percentiles
    picks = sf.select_scored(pred, annotations, MAJORITY, 1, CONFIGS, (1.0,))
    assert max(picks["1.0"]["grid"]) <= 1.0


def test_placeholder_rows_leave_the_four_fold_sums_unchanged():
    curves = pd.DataFrame({"fold": [0, 1, 0, 1], "smooth": 1, "min_duration_s": 0, "merge_gap_s": 0, "threshold": [1.0, 1.0, 2.0, 2.0],
                           **{c: 3.0 for c in sf.PROTOCOL_COUNT_COLUMNS}})
    out = sf.with_held_out_placeholder(curves, 4)
    placeholder = out[out.fold == 4]
    assert len(placeholder) == 2 and (placeholder[sf.PROTOCOL_COUNT_COLUMNS] == 0).all().all()
    pd.testing.assert_frame_equal(out[out.fold != 4].reset_index(drop=True), curves.astype(out.dtypes.to_dict()))


def test_two_gate_selection_ignores_the_held_out_fold(data):
    df, annotations = data
    cfg_a, cfg_c = PostProcessing(1, 12, 0), PostProcessing(3, 0, 30)
    pick = lambda d, a: sf.select_two_gate_fold(d, a, MAJORITY, 1.0, 0, cfg_a, cfg_c, SPEC.two_gate_quantiles)  # noqa: E731
    assert pick(df, annotations) == pick(spoiled(df, 0), _annotations_without_fold(annotations, df, 0))


def test_every_task_of_the_excluded_patient_analysis_removes_the_patient(data):
    df, _ = data
    task = sf.Task("scored", sf.EXCLUDE_SELECTION, "F2", "majority", 0)
    assert 16 not in set(sf.task_frame(df, task, SPEC).subject_id)
    assert 16 in set(sf.task_frame(df, sf.Task("scored", sf.ALL_PATIENTS, "F2", "majority", 0), SPEC).subject_id)


def test_excluded_patient_really_leaves_normalisation_and_selection(data):
    df, annotations = data
    frame_without = df[df.subject_id != 16].reset_index(drop=True)
    changed = df.copy()
    changed.loc[changed.subject_id == 16, ["A1", "C1"]] += 77.0
    a = sf.run_task(sf.Task("scored", sf.EXCLUDE_SELECTION, "F2", "majority", 0), df, annotations, {}, SPEC)
    b = sf.run_task(sf.Task("scored", sf.EXCLUDE_SELECTION, "F2", "majority", 0), changed, annotations, {}, SPEC)
    assert a == b and len(frame_without) < len(df)


def test_validate_rejects_non_finite_eligible_scores(data):
    df, _ = data
    bad = df.copy()
    bad.loc[bad.eligible, "A1"] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        sf.validate_inputs(bad)


# ---- F3 ------------------------------------------------------------------------------

def timeline(score, event=None, n_events=None, ambiguous=None):
    n = len(score)
    return Timeline(subject_id=np.ones(n, int), fold=np.zeros(n, int), second=np.arange(n), score=np.asarray(score, float),
                    decision_s=np.arange(n, dtype=float), evaluable=np.ones(n, bool),
                    event=np.full(n, -1) if event is None else np.asarray(event),
                    ambiguous=np.zeros(n, bool) if ambiguous is None else np.asarray(ambiguous))


def test_two_gate_alarm_is_the_earlier_arms_alarm():
    n = 30
    a, c = np.zeros(n), np.zeros(n)
    a[10:20], c[5:9] = 1, 1
    tl_a, tl_c = timeline(a), timeline(c)
    known_a = sf.smoothed_known(tl_a, 0.5, PostProcessing(1, 3, 0))
    known_c = sf.smoothed_known(tl_c, 0.5, PostProcessing(1, 0, 0))
    m = sf.two_gate_match(tl_a, known_a, known_c, 0, 2)
    assert m["det_alarm_s"].tolist() == [5.0]                        # the gap 9..10 is closed by merging at 2 s


def test_two_gate_uses_each_arms_own_minimum_duration():
    n = 30
    a = np.zeros(n)
    a[10:12] = 1                                                     # 2 s, below A1's minimum of 3 s
    tl = timeline(a)
    known_a = sf.smoothed_known(tl, 0.5, PostProcessing(1, 3, 0))
    known_c = sf.smoothed_known(tl, 9.0, PostProcessing(1, 0, 0))
    assert len(sf.two_gate_match(tl, known_a, known_c, 0, 0)["det_alarm_s"]) == 0


def test_two_gate_merge_gap_is_the_smaller_one(data):
    df, annotations = data
    pick = sf.select_two_gate_fold(df, annotations, MAJORITY, 1.0, 0, PostProcessing(1, 0, 6), PostProcessing(1, 0, 30), SPEC.two_gate_quantiles)
    assert pick["merge_gap_s"] == 6


def test_two_gate_selection_reproduces_protocol_counts(data):
    df, annotations = data
    cfg_a, cfg_c = PostProcessing(1, 12, 0), PostProcessing(3, 0, 30)
    for protocol in (MAJORITY, PUBLISHED):
        a, c, events = sf.two_gate_timelines(df, annotations, protocol, {1}, {3})
        keep = a[1].fold != 2
        tl_a, tl_c = a[1].subset(keep), c[3].subset(keep)
        p = sf.select_two_gate(tl_a, tl_c, events, cfg_a, cfg_c, protocol, 1.0, np.asarray(SPEC.two_gate_quantiles))
        assert p["feasible"]
        m = sf.two_gate_match(tl_a, sf.smoothed_known(tl_a, p["threshold_a"], cfg_a), sf.smoothed_known(tl_c, p["threshold_c"], cfg_c),
                              len(events), p["merge_gap_s"])
        expected = protocol_metrics(protocol_fold_counts(tl_a, events, m), protocol)
        assert p["other_sensitivity"] == pytest.approx(expected["sensitivity"])
        assert p["other_fa_per_h"] == pytest.approx(expected["fa_per_h_protocol"]) and p["other_fa_per_h"] <= 1.0


def test_two_gate_scan_never_enters_past_the_first_excess():
    # The strictest pair already has thousands of alarms. The loosest pair flags everything: one detection, zero
    # false alarms, full sensitivity. It must stay unreachable, as in modeling.events.scan_down.
    n = 3600 * 4
    event = np.full(n, -1)
    event[100:130] = 0
    events = pd.DataFrame({"subject_id": [1], "fold": [0], "event_id": [0], "start_s": [100], "end_s": [130], "duration_s": [30], "evaluable_s": [30]})
    a, c = np.zeros(n), np.zeros(n)
    a[::3] = 2.0
    c[1000:n // 5 + 1000] = 1.0
    cfg = PostProcessing()
    q = np.array([0.5, 0.9])
    pick = sf.select_two_gate(timeline(a, event=event), timeline(c, event=event), events, cfg, cfg, MAJORITY, 1.0, q)
    assert not pick["feasible"] and pick["n_evaluated"] == 1 and pick["threshold_a"] == np.inf


def test_two_gate_prefers_higher_thresholds_on_ties():
    n = 3600
    a, c = np.zeros(n), np.zeros(n)
    a[-1:], c[-1:] = 3.0, 3.0                                       # the same single detection at any positive threshold
    a[-2:-1], c[-2:-1] = 2.0, 2.0
    empty = pd.DataFrame(columns=["subject_id", "fold", "event_id", "start_s", "end_s", "duration_s", "evaluable_s"], dtype=int)
    cfg = PostProcessing()
    pick = sf.select_two_gate(timeline(a), timeline(c), empty, cfg, cfg, MAJORITY, 5.0, np.array([0.9999, 1.0]))
    assert pick["feasible"] and pick["threshold_a"] == 3.0 and pick["threshold_c"] == 3.0


def test_two_gate_reports_an_infeasible_grid_as_no_detections():
    n = 3600
    score = np.zeros(n)
    score[::2] = 1.0                                                 # hundreds of alarms at every grid value
    events = pd.DataFrame(columns=["subject_id", "fold", "event_id", "start_s", "end_s", "duration_s", "evaluable_s"], dtype=int)
    cfg = PostProcessing()
    pick = sf.select_two_gate(timeline(score), timeline(score), events, cfg, cfg, MAJORITY, 1.0, np.array([0.9]))
    assert not pick["feasible"] and pick["threshold_a"] == np.inf and pick["threshold_c"] == np.inf


def test_two_gate_refuses_timelines_of_different_seconds():
    with pytest.raises(ValueError, match="differ"):
        sf.check_same_seconds(timeline(np.zeros(4)), timeline(np.zeros(5)))


def test_timeline_tables_equal_arm_tables(data):
    df, annotations = data
    pred = sf.margin_frame(df, "C1")
    assignment = {f: (PostProcessing(3, 12, 6), 1.0) for f in range(5)}
    timelines, events = protocol_timelines(pred, annotations, MAJORITY, {3})
    ours, theirs = sf.timeline_tables(timelines, events, assignment, MAJORITY), arm_tables(pred, annotations, MAJORITY, assignment)
    assert ours["pooled"] == theirs["pooled"]
    pd.testing.assert_frame_equal(ours["table"], theirs["table"])
    pd.testing.assert_frame_equal(ours["events"], theirs["events"])


def test_two_gate_composite_with_one_gate_off_is_that_arm(data):
    df, annotations = data
    cfg = PostProcessing(3, 12, 6)
    picks = {f: {"config_a": [3, 12, 6], "config_c": [3, 12, 6], "threshold_a": 1.0, "threshold_c": np.inf, "merge_gap_s": 6} for f in range(5)}
    a, c, events = sf.two_gate_timelines(df, annotations, MAJORITY, {3}, {3})
    combined, assignment = sf.two_gate_composite(a, c, picks)
    t = sf.timeline_tables(combined, events, assignment, MAJORITY)
    expected = arm_tables(sf.margin_frame(df, "A1"), annotations, MAJORITY, {f: (cfg, 1.0) for f in range(5)})
    assert t["pooled"]["sensitivity"] == expected["pooled"]["sensitivity"]
    assert t["pooled"]["fa_per_h_protocol"] == expected["pooled"]["fa_per_h_protocol"]
    pd.testing.assert_series_equal(t["events"].latency_s, expected["events"].latency_s)


# ---- reproduction gate ---------------------------------------------------------------

def test_gate_passes_when_phase2_is_reproduced(data, phase2):
    check = sf.reproduction_gate(*data, SPEC, phase2, n_jobs=1)
    assert check.passed.all() and set(check.kind) == {"selection", "metric"} and set(check.arm) == {"A1", "C1"}


def _copy_phase2(source, target):
    (target / "froc").mkdir(parents=True)
    for name in ("froc/selected.csv", "comparison.csv"):
        (target / name).write_bytes((source / name).read_bytes())
    return target


def test_gate_fails_on_a_changed_threshold(data, phase2, tmp_path):
    root = _copy_phase2(phase2, tmp_path / "p")
    s = pd.read_csv(root / "froc" / "selected.csv")
    s.loc[0, "threshold"] += 1e-6
    s.to_csv(root / "froc" / "selected.csv", index=False)
    check = sf.reproduction_gate(*data, SPEC, root, n_jobs=1)
    assert not check.passed.all() and set(check[~check.passed].field) == {"threshold"}


def test_gate_fails_on_a_changed_metric(data, phase2, tmp_path):
    root = _copy_phase2(phase2, tmp_path / "p")
    c = pd.read_csv(root / "comparison.csv")
    c.loc[c.arm == "C1", "sensitivity_short_arm"] += 0.01
    c.to_csv(root / "comparison.csv", index=False)
    check = sf.reproduction_gate(*data, SPEC, root, n_jobs=1)
    assert set(check[~check.passed].field) == {"sensitivity_short_arm"}


def test_gate_fails_on_a_missing_committed_row(data, phase2, tmp_path):
    root = _copy_phase2(phase2, tmp_path / "p")
    s = pd.read_csv(root / "froc" / "selected.csv")
    s.iloc[1:].to_csv(root / "froc" / "selected.csv", index=False)
    assert "row_present" in set(sf.reproduction_gate(*data, SPEC, root, n_jobs=1).query("not passed").field)


def test_a_failed_gate_stops_before_any_selection(data, phase2, tmp_path, monkeypatch):
    root = _copy_phase2(phase2, tmp_path / "p")
    s = pd.read_csv(root / "froc" / "selected.csv")
    s.loc[0, "threshold"] += 1
    s.to_csv(root / "froc" / "selected.csv", index=False)
    called = []
    monkeypatch.setattr(sf, "run_task", lambda *a, **k: called.append(a))
    out = tmp_path / "out"
    with pytest.raises(sf.GateFailed):
        run(*data, root, out)
    assert not called and json.loads((out / "run_manifest.json").read_text())["status"] == "gate_failed"
    assert not (out / "comparison.csv").exists() and not (out / "summary.md").exists()


def test_gate_only_stops_after_the_gate(data, phase2, tmp_path, monkeypatch):
    called = []
    monkeypatch.setattr(sf, "run_task", lambda *a, **k: called.append(a))
    assert run(*data, phase2, tmp_path / "out", gate_only=True) == "gate_passed" and not called
    assert (tmp_path / "out" / "reproduction_check.csv").exists() and not (tmp_path / "out" / "comparison.csv").exists()


def test_inputs_with_another_hash_are_refused(data, phase2):
    with pytest.raises(SystemExit, match="SHA-256"):
        sf.load_inputs(phase2, expected={"A1": "0" * 64, "C1": "0" * 64})


def test_committed_hashes_are_the_phase2_files():
    assert sf.INPUT_SHA256["A1"].startswith("1097ab6dc39dc7f6") and sf.INPUT_SHA256["C1"].startswith("53abf59729353a29")


# ---- bootstrap comparisons -----------------------------------------------------------

def patient_tables(seed=1, n=30):
    rng = np.random.default_rng(seed)
    sid = np.arange(n)
    n_events = rng.integers(1, 8, n)
    n_short = (n_events * rng.uniform(0.2, 0.9, n)).astype(int)
    base = {"subject_id": sid, "n_events": n_events, "n_events_short": n_short, "hours_protocol": rng.uniform(0.5, 2, n)}
    ref = pd.DataFrame({**base, "n_detected": rng.binomial(n_events, 0.3), "n_detected_short": rng.binomial(n_short, 0.2),
                        "n_false_alarms_protocol": rng.integers(0, 3, n)})
    arm = ref.assign(n_detected=np.minimum(ref.n_detected + rng.integers(0, 2, n), n_events),
                     n_detected_short=np.minimum(ref.n_detected_short + rng.integers(0, 2, n), n_short))
    return ref, arm


def event_frames(ref, arm):
    rows = pd.DataFrame({"event_row": range(len(ref)), "subject_id": ref.subject_id, "detected": True, "latency_s": 1.0})
    return rows, rows.assign(latency_s=2.0)


def test_bootstrap_matches_the_paired_bootstrap_resamples():
    ref, arm = patient_tables()
    theirs = paired_bootstrap(ref, arm, *event_frames(ref, arm), n_boot=400, seed=7)
    deltas = sf.bootstrap_deltas(ref, arm, 400, 7)
    for name in ("d_sensitivity", "d_sensitivity_short", "d_fa_per_h"):
        lo, hi = np.nanpercentile(deltas[name], [2.5, 97.5])
        assert (lo, hi) == (theirs[f"{name}_ci_low"], theirs[f"{name}_ci_high"])


def test_identical_arms_have_zero_width_intervals():
    ref, _ = patient_tables()
    ci = sf.simultaneous_intervals(ref, ref, 200, 0)
    assert all(v == 0 for v in ci.values())


def test_simultaneous_intervals_are_wider_than_95_percent():
    ref, arm = patient_tables()
    wide, narrow = sf.simultaneous_intervals(ref, arm, 2000, 0), sf.simultaneous_intervals(ref, arm, 2000, 0, level=0.95)
    assert wide["d_sensitivity_short_ci98_low"] <= narrow["d_sensitivity_short_ci98_low"]
    assert wide["d_sensitivity_short_ci98_high"] >= narrow["d_sensitivity_short_ci98_high"]
    assert sf.SIMULTANEOUS_LEVEL == pytest.approx(0.98333, abs=1e-4)


def test_bootstrap_resamples_whole_patients_with_pairing():
    ref, arm = patient_tables()
    deltas = sf.bootstrap_deltas(ref, arm, 50, 3)
    idx = sf.bootstrap_indices(len(ref), 50, 3)
    for b in (0, 17, 49):
        r, a = ref.iloc[idx[b]], arm.iloc[idx[b]]                    # the same patients in both arms
        assert deltas["d_sensitivity"][b] == pytest.approx(a.n_detected.sum() / a.n_events.sum() - r.n_detected.sum() / r.n_events.sum())
        assert deltas["d_sensitivity_short"][b] == pytest.approx(a.n_detected_short.sum() / a.n_events_short.sum()
                                                                 - r.n_detected_short.sum() / r.n_events_short.sum())
    swapped = sf.bootstrap_deltas(ref.iloc[::-1], arm.iloc[::-1], 50, 3)                # file order must not matter
    np.testing.assert_array_equal(deltas["d_sensitivity"], swapped["d_sensitivity"])


@pytest.mark.parametrize("low,fa,overall,expected", [
    (0.001, 1.10, -0.02, True), (0.0, 1.0, 0.0, False), (0.1, 1.11, 0.0, False), (0.1, 1.0, -0.0201, False)])
def test_success_rule_boundaries(low, fa, overall, expected):
    assert sf.fusion_success(low, fa, overall) is expected


def test_restrict_recomputes_pooled_metrics_and_removes_the_patient(data):
    df, annotations = data
    t = arm_tables(sf.margin_frame(df, "A1"), annotations, MAJORITY, {f: (PostProcessing(3, 12, 6), 0.5) for f in range(5)})
    r = sf.restrict(t, [16])
    assert 16 not in set(r["table"].subject_id) and 16 not in set(r["events"].subject_id) and len(r["table"]) == len(t["table"]) - 1
    assert r["pooled"]["sensitivity"] == r["table"].n_detected.sum() / r["table"].n_events.sum()
    assert sf.restrict(t, []) ["pooled"]["sensitivity"] == pytest.approx(t["pooled"]["sensitivity"])
    assert sf.restrict(t, [])["pooled"]["fa_per_h_protocol"] == pytest.approx(t["pooled"]["fa_per_h_protocol"])


# ---- matched false-alarm rates -------------------------------------------------------

def test_step_threshold_moves_along_the_grid_and_clamps():
    grid = [1.0, 2.0, 3.0]
    assert sf.step_threshold(grid, 2.0, 1) == 3.0 and sf.step_threshold(grid, 2.0, -1) == 1.0
    assert sf.step_threshold(grid, 2.0, 2) == np.inf and sf.step_threshold(grid, 2.0, -9) == 1.0
    assert sf.step_threshold(grid, np.inf, 0) == np.inf and sf.step_threshold(grid, np.inf, -1) == 3.0


def test_interpolation_is_on_log_fa_and_undefined_outside_the_range():
    fa, sens = np.array([0.5, 2.0, 8.0]), np.array([0.1, 0.3, 0.5])
    assert sf.interpolate_sensitivity(fa, sens, 1.0) == pytest.approx(0.2)
    assert np.isnan(sf.interpolate_sensitivity(fa, sens, 0.1)) and np.isnan(sf.interpolate_sensitivity(fa, sens, 9.0))


def test_interpolation_stops_at_the_fa_peak_and_handles_ties():
    fa = np.array([0.0, 1.0, 1.0, 4.0, 2.0])           # strictest first, the FA/h peak is at index 3
    sens = np.array([0.0, 0.2, 0.3, 0.6, 0.99])
    assert sf.interpolate_sensitivity(fa, sens, 1.0) == pytest.approx(0.3)
    assert sf.interpolate_sensitivity(fa, sens, 2.0) == pytest.approx(0.45)


def test_interpolation_of_empty_curves_is_nan():
    assert np.isnan(sf.interpolate_sensitivity(np.array([0.0, 0.0]), np.array([0.0, 0.1]), 1.0))


def curve(sens_scale):
    steps = np.array([1, 0, -1])
    fa = np.tile([[1.0], [2.0], [4.0]], (1, 4))
    detected = np.tile(np.array([[1], [2], [3]]) * sens_scale, (1, 4))
    return sf.Curve(steps, detected, detected / 2, fa, np.full(4, 4.0), np.full(4, 4.0), np.ones(4))


def test_matched_fa_uses_the_lowest_realised_rate_and_pairs_resamples():
    curves = {"F2": curve(1.0), "F1": curve(0.5), "F3": curve(0.5), "C1": curve(0.5), "A1": curve(0.5)}
    rows = pd.DataFrame(sf.matched_fa_rows(curves, n_boot=30, seed=1))
    lowest = rows[(rows.fa_point == "lowest_realised") & (rows.method == "F2") & (rows.reference == "C1")].iloc[0]
    assert lowest.fa_value == 2.0
    assert lowest.sensitivity_method == pytest.approx(0.5) and lowest.sensitivity_ref == pytest.approx(0.25)
    # equal curves across patients: every resample gives the same difference, so the interval has no width
    assert lowest.d_sensitivity_ci_low == pytest.approx(0.25) and lowest.d_sensitivity_ci_high == pytest.approx(0.25)


def test_step_zero_of_a_curve_equals_the_operating_point(data):
    df, annotations = data
    assignment = {f: (PostProcessing(3, 12, 6), 0.5) for f in range(5)}
    pred = sf.margin_frame(df, "A1")
    timelines, events = protocol_timelines(pred, annotations, MAJORITY, {3})
    tables = arm_tables(pred, annotations, MAJORITY, assignment)
    grids = sf.reference_grid(timelines, assignment)
    grids = {f: sorted({*g, 0.5}) for f, g in grids.items()}
    c = sf.scored_curve(timelines, events, assignment, grids, MAJORITY, (-1, 0, 1), np.sort(df.subject_id.unique()))
    i = np.flatnonzero(c.steps == 0)[0]
    assert c.detected[i].sum() == tables["table"].n_detected.sum() and c.false_alarms[i].sum() == tables["table"].n_false_alarms_protocol.sum()


# ---- reports -------------------------------------------------------------------------

def test_final_tables_label_stage_1_and_only_f2_can_be_primary(complete_run):
    comparison = pd.read_csv(complete_run / "comparison.csv")
    primary = comparison[comparison.primary]
    assert len(primary) == 1 and primary.iloc[0][["arm", "reference", "analysis"]].tolist() == ["F2", "C1", sf.ALL_PATIENTS]
    assert comparison.stage.eq(sf.STAGE_1_LABEL).all() and comparison[~comparison.primary].success.isna().all()
    assert set(comparison.role) == {"primary", "secondary", "exploratory"}
    assert sf.STAGE_1_LABEL in (complete_run / "summary.md").read_text()
    manifest = json.loads((complete_run / "run_manifest.json").read_text())
    assert manifest["status"] == "complete" and manifest["stage"] == sf.STAGE_1_LABEL and manifest["primary_method"] == "F2"


def test_final_tables_hold_every_analysis(complete_run):
    comparison = pd.read_csv(complete_run / "comparison.csv")
    assert {sf.ALL_PATIENTS, sf.EXCLUDE_EVAL, sf.EXCLUDE_TOP, sf.EXCLUDE_SELECTION} == set(comparison.analysis)
    assert comparison[comparison.analysis != sf.ALL_PATIENTS].post_hoc.all() and not comparison[comparison.analysis == sf.ALL_PATIENTS].post_hoc.any()
    assert set(comparison[comparison.analysis == sf.EXCLUDE_SELECTION].arm) == {"F2"}
    assert (comparison[comparison.analysis == sf.EXCLUDE_EVAL].n_patients == 14).all()
    bins = pd.read_csv(complete_run / "duration_bins.csv")
    assert {"all", "<60 s", ">=60 s", *sf.DURATION_LABELS} == set(bins.scope) and bins[bins.underpowered].scope.eq("<12 s").all()
    assert (bins.both + bins.method_only + bins.ref_only + bins.neither == bins.n_events).all()
    assert bins[(bins.scope == "<60 s") & (bins.method == "C1")].d_sensitivity.eq(0).all()
    assert pd.read_csv(complete_run / "per_patient.csv").subject_id.nunique() == 15
    assert set(pd.read_csv(complete_run / "matched_fa.csv").method) == {"F1", "F2", "F3"}
    influence = pd.read_csv(complete_run / "patient_influence.csv")
    assert influence.left_out.nunique() == 15 and influence.fold.between(0, 4).all()


def test_f3_has_no_window_scores_but_scored_methods_do(complete_run):
    folds = pd.read_csv(complete_run / "per_fold.csv")
    assert folds[folds.method == "F3"].auroc.isna().all() and folds[folds.method == "F2"].auroc.notna().all()


def test_every_patient_is_counted_once_per_method(complete_run):
    pat = pd.read_csv(complete_run / "per_patient.csv")
    assert not pat.duplicated(["method", "protocol", "fa_target", "subject_id"]).any()
    assert pat.groupby("method").n_events.sum().nunique() == 1


def test_influence_rows_leave_out_exactly_one_patient():
    ref, arm = patient_tables(n=6)
    pat = pd.DataFrame({"subject_id": ref.subject_id, "fold": 0})
    rows = pd.DataFrame(sf.influence_rows({"table": arm, "patients": pat}, {"table": ref, "patients": pat}))
    keep = ref.subject_id != 0
    expected = arm[keep].n_detected_short.sum() / arm[keep].n_events_short.sum() - ref[keep].n_detected_short.sum() / ref[keep].n_events_short.sum()
    assert rows[rows.left_out == 0].d_short.iloc[0] == pytest.approx(expected)


# ---- resumability ---------------------------------------------------------------------

@pytest.fixture
def counting(monkeypatch):
    original, calls = sf.run_task, []

    def counted(task, *a, **k):
        calls.append(task.name)
        return original(task, *a, **k)
    monkeypatch.setattr(sf, "run_task", counted)
    return calls


def read_tables(out):
    return {p.name: p.read_text() for p in out.glob("*.csv") if p.name != "reproduction_check.csv"}


def test_a_stopped_run_resumes_and_equals_an_uninterrupted_run(data, phase2, complete_run, tmp_path, counting):
    out = tmp_path / "resume"
    guard = FakeGuard(out, stop_after=2)                       # check_start, then the first chunk, then stop
    assert run(*data, phase2, out, guard) == "stopped"
    first = list(counting)
    assert 1 <= len(first) < len(sf.task_list(SPEC, range(5)))
    assert not (out / "comparison.csv").exists() and not (out / "summary.md").exists()
    assert json.loads((out / "run_manifest.json").read_text())["status"] == "stopped"
    counting.clear()
    assert run(*data, phase2, out) == "complete"
    assert not set(first) & set(counting)
    assert len(counting) == len(sf.task_list(SPEC, range(5))) - len(first)
    assert read_tables(out) == {k: v for k, v in read_tables(complete_run).items()}


def test_a_complete_run_cannot_be_repeated_in_place(data, phase2, complete_run):
    with pytest.raises(SystemExit, match="complete run"):
        run(*data, phase2, complete_run)


def test_checkpoints_of_another_spec_are_refused(data, phase2, tmp_path):
    out = tmp_path / "spec"
    assert run(*data, phase2, out, gate_only=True) == "gate_passed"
    with pytest.raises(SystemExit, match="another specification"):
        run(*data, phase2, out, spec=sf.dataclasses.replace(SPEC, n_boot=41), gate_only=True)


def test_a_corrupt_checkpoint_is_recomputed(data, phase2, tmp_path, counting):
    out = tmp_path / "corrupt"
    assert run(*data, phase2, out, FakeGuard(out, stop_after=2)) == "stopped"
    first = counting[0]
    (out / "checkpoints" / f"{first}.json").write_text("{not json")
    counting.clear()
    assert run(*data, phase2, out) == "complete" and first in counting


def test_checkpoints_store_infinite_thresholds_exactly(tmp_path):
    guard = FakeGuard(tmp_path)
    sf.write_json(tmp_path / "x.json", {"fingerprint": "f", "result": {"t": float("inf"), "s": 0.1 + 0.2}}, guard)
    assert sf.load_checkpoint(tmp_path / "x.json", "f") == {"t": float("inf"), "s": 0.1 + 0.2}


def test_task_list_starts_with_the_primary_method():
    tasks = sf.task_list(SPEC, range(5))
    assert tasks[0].method == "F2" and tasks[0].outer == 0
    assert len({t.name for t in tasks}) == len(tasks)


# ---- safeguards -----------------------------------------------------------------------

def test_the_disk_floor_is_1_5_gib():
    assert sf.MIN_FREE_BYTES == int(1.5 * GIB) and sf.STOP_FREE_BYTES > sf.MIN_FREE_BYTES and sf.START_FREE_BYTES > sf.STOP_FREE_BYTES


def test_no_write_may_cross_the_floor(tmp_path):
    guard = FakeGuard(tmp_path, free=sf.MIN_FREE_BYTES + 100)
    sf.atomic_write(tmp_path / "ok", b"x" * 100, guard)
    with pytest.raises(sf.ResourceStop, match="floor"):
        sf.atomic_write(tmp_path / "no", b"x" * 101, guard)
    assert not (tmp_path / "no").exists() and not list(tmp_path.glob(".no*"))


def test_check_stops_above_the_floor(tmp_path):
    with pytest.raises(sf.ResourceStop, match="free disk"):
        FakeGuard(tmp_path, free=sf.STOP_FREE_BYTES - 1).check()
    FakeGuard(tmp_path, free=sf.STOP_FREE_BYTES).check()


def test_start_needs_more_disk_than_running(tmp_path):
    with pytest.raises(sf.ResourceStop, match="start level"):
        FakeGuard(tmp_path, free=sf.START_FREE_BYTES - 1).check_start()


def test_swap_and_other_jobs_stop_the_run(tmp_path):
    with pytest.raises(sf.ResourceStop, match="swap"):
        FakeGuard(tmp_path, swap=sf.MAX_SWAP_BYTES + 1).check()
    with pytest.raises(sf.ResourceStop, match="another modeling job"):
        FakeGuard(tmp_path, others=["python -m modeling.hp_pilot --train"]).check()


def test_a_stop_at_launch_changes_nothing(data, phase2, tmp_path, counting):
    out = tmp_path / "busy"
    assert run(*data, phase2, out, FakeGuard(out, others=["python -m modeling.hp_pilot"])) == "stopped"
    assert not counting and not (out / "reproduction_check.csv").exists()


def test_time_budget_and_projection(tmp_path):
    guard = FakeGuard(tmp_path)
    guard.started = time.time() - sf.MAX_SECONDS - 1
    with pytest.raises(sf.ResourceStop, match="run time"):
        guard.check()
    guard = FakeGuard(tmp_path)
    guard.check_projection(1, 2, 60.0)
    with pytest.raises(sf.ResourceStop, match="projected"):
        guard.check_projection(1, 1000, 60.0)


def test_watchdog_interrupts_the_main_thread_with_a_resource_stop(tmp_path):
    guard = FakeGuard(tmp_path, free=sf.STOP_FREE_BYTES - 1)
    with pytest.raises(sf.ResourceStop, match="free disk"):
        with guard.watching(interval=0.02):
            for _ in range(2000):
                time.sleep(0.01)


def test_other_process_detection_skips_own_ancestors(monkeypatch):
    import os
    me, parent = os.getpid(), os.getppid()
    listing = (f"{me} {parent} python -m modeling.short_fusion\n{parent} 1 bash -c python -m modeling.short_fusion\n"
               "99999 1 python -m modeling.hp_pilot --train\n99998 1 python -m pytest\n")
    monkeypatch.setattr(sf.subprocess, "run", lambda *a, **k: type("R", (), {"stdout": listing})())
    assert sf.other_modeling_processes() == ["python -m modeling.hp_pilot --train"]


def test_unreadable_swap_stops(monkeypatch):
    monkeypatch.setattr(sf.subprocess, "run", lambda *a, **k: type("R", (), {"stdout": "nothing useful"})())
    with pytest.raises(sf.ResourceStop, match="swap"):
        sf.swap_used_bytes()


def test_results_directories_other_than_short_fusion_are_refused():
    for bad in ("phase2", "phase1/froc", "events", "hp_pilot", "."):
        with pytest.raises(SystemExit, match="only results/short_fusion"):
            sf.check_out_dir(sf.RESULTS_DIR / bad)
    sf.check_out_dir(sf.RESULTS_DIR / "short_fusion")
    sf.check_out_dir(sf.RESULTS_DIR / "short_fusion_rerun")


def test_more_than_three_workers_are_refused(data, phase2, tmp_path):
    with pytest.raises(SystemExit, match="at most"):
        sf.run_experiment(*data, SPEC, tmp_path / "o", phase2, FakeGuard(tmp_path), HASHES, n_jobs=4)


def test_the_command_refuses_real_data_without_confirmation(monkeypatch):
    monkeypatch.setattr("sys.argv", ["short_fusion"])
    with pytest.raises(SystemExit, match="confirm-real-data"):
        sf.main()
