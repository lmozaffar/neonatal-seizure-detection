"""Synthetic-data tests of modeling.consensus_evaluate. No real predictions, annotations or EEG are read."""

import inspect
import json

import numpy as np
import pandas as pd
import pytest

import modeling.consensus_evaluate as ce
import modeling.events as events_module
import modeling.phase1_froc as froc
import modeling.phase2_evaluate as phase2
import modeling.protocols as protocols
from modeling.events import PostProcessing, match
from modeling.phase1_froc import choose, evaluate_protocol_assignment, protocol_fold_curves, protocol_timelines, run_model
from modeling.phase2_evaluate import arm_tables, comparison_row
from modeling.protocols import MAJORITY, PUBLISHED, UNANIMOUS, build_protocol_timeline, protocol_metrics, protocol_seconds

CONFIGS = [PostProcessing(), PostProcessing(1, 12, 0), PostProcessing(3, 0, 6), PostProcessing(3, 12, 6)]
TARGETS = (1.0, 0.5)
N_BOOT = 30
N_S = 1800


def annotation(rng):
    """(3, n): an all-3 long seizure, an all-3 run under 10 s, a 2-of-3 run and a 1-of-3 run, at random times."""
    ann = np.zeros((3, N_S))
    starts = np.sort(rng.choice(np.arange(60, N_S - 200, 150), 4, replace=False))
    long_len = int(rng.integers(30, 100))
    ann[:, starts[0]:starts[0] + long_len] = 1
    ann[:, starts[1]:starts[1] + 6] = 1
    ann[:2, starts[2]:starts[2] + 40] = 1
    ann[2, starts[3]:starts[3] + 40] = 1
    return ann


def windows(ann, rng, subject, fold, signal=1.0):
    start = np.arange(0, N_S - 12 + 1, 6.0)
    votes = ann.sum(axis=0)
    level = np.array([votes[int(s):int(s) + 12].mean() for s in start])
    return pd.DataFrame({"subject_id": subject, "start_s": start, "end_s": start + 12, "label": 0, "eligible": True,
                         "score": signal * level + rng.normal(0, 0.45, len(start)), "fold": fold})


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(0)
    annotations = {s: annotation(rng) for s in range(1, 13)}
    predictions = {name: pd.concat([windows(annotations[s], rng, s, (s - 1) % 4, signal) for s in annotations], ignore_index=True)
                   for name, signal in (("A0", 0.7), ("C1", 1.2))}
    return predictions, annotations


@pytest.fixture(scope="module")
def sources(data, tmp_path_factory):
    """Saved selections, points, counts and comparison rows, written the way Phases 1 and 2 write them."""
    predictions, annotations = data
    root = tmp_path_factory.mktemp("saved")
    arms = []
    for name, model, feature_set, proto in (("A0", "SVC", "set2", [MAJORITY, UNANIMOUS, PUBLISHED]), ("C1", "C1", "phase2", [MAJORITY, PUBLISHED])):
        out = run_model(predictions[name], annotations, proto, CONFIGS, TARGETS)
        d = root / name
        d.mkdir()
        key = {"model": model, "feature_set": feature_set}
        pd.DataFrame([{**key, **r} for r in out["selected"]]).to_csv(d / "selected.csv", index=False)
        pd.DataFrame([{**key, **r} for r in out["points"]]).to_csv(d / "operating_points.csv", index=False)
        if name == "A0":
            pd.DataFrame(out["counts"]).to_csv(root / "protocol_counts.csv", index=False)
        path = root / f"{name}.parquet"
        predictions[name].to_parquet(path)
        arms.append(ce.Arm(name, path, d, model, feature_set))
    src = ce.Sources(tuple(arms), root / "comparison.csv", root / "protocol_counts.csv", (), root / "manifest.json")
    rows = []
    for target in TARGETS:
        t = {a.name: arm_tables(predictions[a.name], annotations, PUBLISHED, ce.saved_assignment(a, PUBLISHED.name, target)) for a in arms}
        rows.append(comparison_row("C1", "A0", False, PUBLISHED.name, target, t["C1"], t["A0"], N_BOOT))
    pd.DataFrame(rows).to_csv(src.comparison_csv, index=False)
    return src


# ---- definitions preserved ------------------------------------------------------------

def test_references_are_the_stated_definitions():
    assert ce.R330 is PUBLISHED
    assert (ce.R343.min_votes, ce.R343.min_event_s, ce.R343.fa_lenient, ce.R343.hours_agreed) == (3, 0, True, True)


@pytest.mark.parametrize("module, name", [(froc, "evaluate_protocol_assignment"), (froc, "protocol_timelines"), (froc, "protocol_fold_curves"),
                                          (phase2, "arm_tables"), (phase2, "comparison_row"), (events_module, "scan_down"),
                                          (protocols, "as_scan_counts")])
def test_shared_functions_are_imported_not_copied(module, name):
    assert getattr(ce, name) is getattr(module, name)


def test_no_matching_or_counting_is_reimplemented():
    source = inspect.getsource(ce)
    for name in ("match", "fold_counts", "smooth_scores", "protocol_metrics", "build_protocol_timeline", "bootstrap_ci", "paired_bootstrap", "scan_down"):
        assert f"def {name}(" not in source


def test_r343_keeps_runs_under_10s_that_r330_makes_ambiguous():
    ann = np.zeros((3, 100))
    ann[:, 20:26] = 1
    ann[:, 50:70] = 1
    _, ref_343, amb_343 = protocol_seconds(ann, ce.R343)
    _, ref_330, amb_330 = protocol_seconds(ann, ce.R330)
    assert ref_343[20:26].all() and ref_343[50:70].all() and not amb_343.any()
    assert not ref_330[20:26].any() and amb_330[20:26].all() and ref_330[50:70].all()


def test_r343_false_alarms_and_hours():
    """A detection on 1-of-3 time is not a false alarm; on unmarked time it is; hours are seconds with 0 or 3 votes."""
    n = 240
    ann = np.zeros((3, n))
    ann[:, 60:90] = 1
    ann[0, 120:150] = 1
    start = np.arange(0, n - 12 + 1, 6.0)
    score = np.zeros(len(start))
    score[(start >= 120) & (start <= 138)] = 2       # on 1-of-3 time
    score[(start >= 180) & (start <= 198)] = 2       # on unmarked time
    pred = pd.DataFrame({"subject_id": 1, "start_s": start, "end_s": start + 12, "label": 0, "eligible": True, "score": score, "fold": 0})
    tl, ev = build_protocol_timeline(pred, {1: ann}, ce.R343)
    m = match(tl, 1.0, len(ev))
    counts = protocols.protocol_fold_counts(tl, ev, m)
    metrics = protocol_metrics(counts, ce.R343)
    assert metrics["n_detected"] == 0 and metrics["n_false_alarms_protocol"] == 1
    assert metrics["hours_protocol"] == (tl.evaluable.sum() - 30) / 3600


def test_r343_counts_equal_unanimous_counts(data):
    """R343 differs from the unanimous protocol only in which false-alarm count and hours it reports."""
    predictions, annotations = data
    assignment = {f: (PostProcessing(), 1.5) for f in range(4)}
    a_t, a_e = protocol_timelines(predictions["C1"], annotations, ce.R343, {1})
    u_t, u_e = protocol_timelines(predictions["C1"], annotations, UNANIMOUS, {1})
    assert a_e.equals(u_e)
    a = evaluate_protocol_assignment(a_t, a_e, assignment, ce.R343)
    u = evaluate_protocol_assignment(u_t, u_e, assignment, UNANIMOUS)
    for c in ce.UNANIMOUS_SHARED:
        assert ce.same(a[c], u[c]), c
    assert ce.same(a["fa_per_h_protocol"], u["fa_per_h_agreed"])


def test_raw_vote_counts_agree_with_the_timeline(data):
    predictions, annotations = data
    timelines, events = protocol_timelines(predictions["C1"], annotations, ce.R343, {1})
    raw = ce.raw_vote_counts(timelines[1], annotations)
    assert raw["wrong_event_seconds"] == 0 and raw["wrong_ambiguous_seconds"] == 0 and raw["n_events"] == len(events)


# ---- retuned selection ----------------------------------------------------------------

def test_choice_rule_equals_choose_on_the_same_curves(data):
    """Given the same candidate thresholds, the selection equals modeling.phase1_froc.choose."""
    predictions, annotations = data
    timelines, events = protocol_timelines(predictions["C1"], annotations, ce.R343, {1, 3})
    fc = protocol_fold_curves(timelines, events, CONFIGS)
    expected, _ = choose(fc, CONFIGS, ce.R343, 1.0)
    curves = {f: fc[fc.fold != f] for f in sorted(fc.fold.unique().tolist())}
    actual, _ = ce.choose_other_folds(curves, CONFIGS, ce.R343, 1.0)
    assert actual == expected["postprocessed"]


def test_candidate_thresholds_come_from_other_folds_only(data):
    predictions, annotations = data
    timelines, events = protocol_timelines(predictions["C1"], annotations, ce.R343, {1})
    curves = ce.other_fold_curves(timelines, events, [PostProcessing()])
    tl = timelines[1]
    for fold, fc in curves.items():
        assert fold not in set(fc.fold)
        other = tl.subset(tl.fold != fold)
        expected = np.unique(np.quantile(other.score[other.evaluable], events_module.QUANTILES))
        assert np.array_equal(np.sort(fc.threshold.unique()), expected)


def test_held_out_fold_cannot_influence_its_own_selection(data):
    predictions, annotations = data
    changed = predictions["C1"].copy()
    held_out = changed.fold == 0
    changed.loc[held_out, "score"] = changed.loc[held_out, "score"] * -5 + 3
    changed_annotations = {s: (a if s % 4 != 1 else np.zeros_like(a)) for s, a in annotations.items()}

    def choice(p, a):
        timelines, events = protocol_timelines(p, a, ce.R343, {1, 3})
        return ce.choose_other_folds(ce.other_fold_curves(timelines, events, CONFIGS), CONFIGS, ce.R343, 1.0)[0]

    original, modified = choice(predictions["C1"], annotations), choice(changed, changed_annotations)
    assert modified[0] == original[0]
    assert modified != original                     # the other folds do use fold 0


def test_curves_containing_the_held_out_fold_are_refused(data):
    predictions, annotations = data
    timelines, events = protocol_timelines(predictions["C1"], annotations, ce.R343, {1})
    fc = protocol_fold_curves(timelines, events, [PostProcessing()])
    with pytest.raises(ValueError):
        ce.choose_other_folds({0: fc}, [PostProcessing()], ce.R343, 1.0)


# ---- gate -----------------------------------------------------------------------------

def gate(data, sources):
    return ce.run_gate(*data, sources, N_BOOT, expected_n=None)


def test_gate_passes_on_faithful_saved_results(data, sources):
    first, second = gate(data, sources)
    assert first.passed.all() and second.passed.all()
    assert set(first.kind) == {"operating_point", "comparison", "inputs"}
    assert {"raw_votes", "protocol_counts", "same_events", "unanimous_counts", "r343_fa_definition"} <= set(second.kind)


def test_gate_fails_on_one_changed_saved_value(data, sources, tmp_path):
    arm = sources.arm("C1")
    copy = tmp_path / "C1"
    copy.mkdir()
    (copy / "selected.csv").write_bytes((arm.froc_dir / "selected.csv").read_bytes())
    points = pd.read_csv(arm.froc_dir / "operating_points.csv")
    i = points.index[points.protocol == PUBLISHED.name][0]
    points.loc[i, "n_detected"] += 1
    points.to_csv(copy / "operating_points.csv", index=False)
    changed = ce.Sources((sources.arm("A0"), ce.Arm("C1", arm.predictions, copy, arm.model, arm.feature_set)), sources.comparison_csv,
                         sources.protocol_counts_csv, (), sources.tbd_manifest)
    first, _ = gate(data, changed)
    failed = first[~first.passed]
    assert list(failed.column) == ["n_detected"] and len(failed) == 1


def test_gate_fails_when_expected_event_count_is_wrong(data, sources):
    first, _ = ce.run_gate(*data, sources, N_BOOT, expected_n={ce.R330.name: 330, ce.R343.name: 343})
    assert not first[first.kind == "expected_events"].passed.all()


def test_evaluate_needs_a_passed_gate_with_the_same_inputs(tmp_path):
    with pytest.raises(SystemExit):
        ce.require_gate(tmp_path, {"a": "1"})
    (tmp_path / "gate.json").write_text(json.dumps({"passed": False, "input_sha256": {"a": "1"}}))
    with pytest.raises(SystemExit):
        ce.require_gate(tmp_path, {"a": "1"})
    (tmp_path / "gate.json").write_text(json.dumps({"passed": True, "input_sha256": {"a": "1"}}))
    ce.require_gate(tmp_path, {"a": "1"})
    with pytest.raises(SystemExit):
        ce.require_gate(tmp_path, {"a": "2"})


@pytest.mark.parametrize("status", ["pilot_complete", "train_complete", "running", "stopped"])
def test_refuses_to_start_before_tbd_is_complete(tmp_path, status):
    path = tmp_path / "m.json"
    path.write_text(json.dumps({"status": status}))
    with pytest.raises(SystemExit):
        ce.require_tbd_complete(path)


def test_starts_when_tbd_is_complete_and_refuses_a_missing_manifest(tmp_path):
    path = tmp_path / "m.json"
    with pytest.raises(SystemExit):
        ce.require_tbd_complete(path)
    path.write_text(json.dumps({"status": "complete"}))
    ce.require_tbd_complete(path)


def test_refuses_outputs_outside_consensus_eval():
    for bad in (ce.RESULTS_DIR / "phase2", ce.RESULTS_DIR / "phase1" / "froc", ce.RESULTS_DIR / "temporal_c1", ce.RESULTS_DIR):
        with pytest.raises(SystemExit):
            ce.check_out_dir(bad)
    ce.check_out_dir(ce.OUT_DIR)
    ce.check_out_dir(ce.OUT_DIR / "sub")


# ---- evaluation -----------------------------------------------------------------------

class _Guard:
    def check_write(self, n):
        pass


@pytest.fixture(scope="module")
def results(data, sources):
    return ce.evaluate_all(*data, sources, CONFIGS, N_BOOT, TARGETS)


def test_results_keep_references_and_threshold_sources_apart(results):
    assert set(results) == {(r.name, s) for r in (ce.R330, ce.R343) for s in (ce.UNCHANGED, ce.RETUNED)}
    for (reference, source), tables in results.items():
        for name, frame in tables.items():
            assert set(frame.reference) == {ce.REFERENCES[reference]}, name
            assert set(frame.threshold_source) == {source}, name


def test_unchanged_thresholds_are_the_saved_majority_ones(results, sources):
    for reference in (ce.R330, ce.R343):
        selected = results[reference.name, ce.UNCHANGED]["selected"]
        for arm in sources.arms:
            for target in TARGETS:
                saved = ce.saved_assignment(arm, MAJORITY.name, target)
                rows = selected[(selected.model == arm.name) & (selected.fa_target == target)]
                assert {int(r.fold): float(r.threshold) for r in rows.itertuples()} == {f: t for f, (_, t) in saved.items()}


def test_operating_points_report_the_requested_quantities(results, data):
    op = results[ce.R343.name, ce.UNCHANGED]["operating_points"]
    assert set(op.model) == {"A0", "C1"}
    for c in ("n_events", "sensitivity", "sensitivity_ci_low", "sensitivity_ci_high", "n_events_short", "sensitivity_short", "sensitivity_short_ci_low",
              "fa_per_h", "fa_per_h_ci_low", "fa_per_h_ci_high", "realised_fa_above_target"):
        assert c in op
    assert (op.sensitivity_ci_low <= op.sensitivity_ci_high).all()
    assert (op.n_events == 24).all()                 # 12 patients: one long and one under-10 s all-3 run each
    assert (results[ce.R330.name, ce.UNCHANGED]["operating_points"].n_events == 12).all()


def test_per_fold_sums_to_the_pooled_counts(results):
    for tables in results.values():
        op = tables["operating_points"].set_index(["model", "fa_target"])
        summed = tables["per_fold"].groupby(["model", "fa_target"])[["n_events", "n_detected", "n_events_short", "n_detected_short", "n_false_alarms"]].sum()
        for c in summed.columns:
            assert (summed[c] == op[c].loc[summed.index]).all(), c


def test_comparison_is_c1_minus_a0(results):
    for tables in results.values():
        op, cmp = tables["operating_points"], tables["comparison"]
        assert set(cmp.arm) == {"C1"} and set(cmp.comparator) == {"A0"}
        for row in cmp.itertuples():
            s = op[op.fa_target == row.fa_target].set_index("model").sensitivity
            assert row.d_sensitivity == pytest.approx(s["C1"] - s["A0"])


def test_outputs_are_written_to_separate_folders_and_summary_labels_sources(results, tmp_path):
    ce.write_results(results, tmp_path, _Guard())
    for folder in ce.REFERENCES.values():
        for source in (ce.UNCHANGED, ce.RETUNED):
            for name in ("operating_points", "comparison", "per_fold", "per_patient", "selected"):
                assert (tmp_path / folder / source / f"{name}.csv").exists()
    text = (tmp_path / "summary.md").read_text()
    for label in ce.SOURCE_LABELS.values():
        assert label in text
    assert "Post hoc" in text and "must not be pooled" in text
