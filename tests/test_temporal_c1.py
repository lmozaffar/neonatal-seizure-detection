"""Synthetic-data tests of modeling.temporal_c1. No real predictions, annotations or EEG are read."""

import functools
import json

import numpy as np
import pandas as pd
import pytest
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import modeling.short_fusion as sf
import modeling.temporal_c1 as tc
import modeling.temporal_features as tf
from modeling.common import RESULTS_DIR, training_mask
from modeling.events import PostProcessing
from modeling.phase1_froc import run_model
from modeling.phase2_evaluate import arm_tables, comparison_row
from modeling.phase2_features import FEATURE_SET_NAME
from modeling.protocols import MAJORITY
from modeling.run_experiments import PREDICTION_COLUMNS

GIB = 1024 ** 3
SMALL_CONFIGS = (PostProcessing(), PostProcessing(1, 12, 0), PostProcessing(3, 0, 30))
SPEC = tc.Spec(protocols=("majority",), fa_targets=(1.0,), configs=SMALL_CONFIGS, steps=tuple(range(-6, 7)), n_boot=30, top_k_short=2,
               excluded_patient=1, high_contamination=(2,))
FACTORY = functools.partial(make_pipeline, SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=200))
N_WINDOWS, N_PATIENTS = 90, 10


class FakeGuard(sf.ResourceGuard):
    def __init__(self, path, free=100 * GIB, swap=0, others=()):
        super().__init__(path)
        self.free, self.swap, self.others = free, swap, list(others)

    def free_bytes(self):
        return self.free

    def swap_bytes(self):
        return self.swap

    def other_jobs(self):
        return self.others


# ---- synthetic data --------------------------------------------------------------------

def make_inputs(seed=0):
    rng = np.random.default_rng(seed)
    rows, c1 = [], []
    annotations, seizures = {}, []
    for p in range(1, N_PATIENTS + 1):
        n = N_WINDOWS
        label = np.zeros(n, int)
        marks = np.zeros((3, 6 * n + 12))
        for start in (20, 55):
            label[start:start + 4] = 1
            marks[:, 6 * start + 3:6 * start + 21] = 1
            seizures.append((p, 6 * start + 3, 6 * start + 21))
        eligible = np.ones(n, bool)
        eligible[70:72] = False
        x = rng.lognormal(0, 0.3, (n, 18, tf.N_C1_FEATURES)).astype(np.float32)
        x[label == 1] *= 3
        x[~eligible] = np.nan
        c1.append(x)
        annotations[p] = marks
        rows.append(pd.DataFrame({"subject_id": p, "window_index": np.arange(n), "start_s": np.arange(n) * 6.0, "end_s": np.arange(n) * 6.0 + 12,
                                  "label": label, "eligible": eligible, "unusable": False, "fold": (p - 1) % 5}))
    frame = pd.concat(rows, ignore_index=True)
    features = np.concatenate(c1)
    valid = np.tile(frame.eligible.to_numpy()[:, None], (1, 18))
    labels = np.where(frame.label.to_numpy()[:, None] == 1, 1, 0).astype(np.int8) * np.ones((1, 18), np.int8)
    labels = labels.astype(np.int8)
    return tc.Inputs(frame, features, valid, labels, {"synthetic": "x" * 64}), annotations


@pytest.fixture(scope="module")
def data():
    return make_inputs()


def committed_files(directory, inputs, annotations):
    """A Phase 2 directory for the synthetic C1: predictions, channel scores, selections and comparison rows."""
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "predictions").mkdir()
    (directory / "froc").mkdir()
    channel_scores = np.full(inputs.valid.shape, np.nan, np.float32)
    fold = inputs.frame.fold.to_numpy()
    for f, scores, *_ in tc.train_folds(inputs.c1, inputs, range(5), 1, FACTORY):
        channel_scores[fold == f] = scores
    np.save(directory / "predictions" / "channel_scores_C1.npy", channel_scores)
    pred = tc.predictions_frame(inputs.frame, channel_scores)
    pred.to_parquet(directory / "predictions" / f"predictions_C1_{FEATURE_SET_NAME}.parquet", index=False)
    new = run_model(pred, annotations, [MAJORITY], list(SMALL_CONFIGS), (1.0,))["selected"]
    pd.DataFrame(new).assign(model="C1", feature_set=FEATURE_SET_NAME).to_csv(directory / "froc" / "selected.csv", index=False)
    tables = arm_tables(pred, annotations, MAJORITY, tc.rows_assignment(new, "majority", 1.0))
    row = comparison_row("C1", "A0", False, "majority", 1.0, tables, tables, n_boot=5)
    pd.DataFrame([row]).to_csv(directory / "comparison.csv", index=False)
    return directory


@pytest.fixture(scope="module")
def phase2(data, tmp_path_factory):
    return committed_files(tmp_path_factory.mktemp("phase2"), *data)


def stage(name, inputs, annotations, phase2_dir, out, guard=None, n_jobs=1):
    return tc.run_stage(name, inputs, annotations, SPEC, out, phase2_dir, guard or FakeGuard(out), n_jobs=n_jobs, factory=FACTORY)


# ---- rules -----------------------------------------------------------------------------

def verdict_inputs(gain=0.05, low=0.01, overall_low=-0.01, realised=1.0):
    common = {"protocol": "majority", "fa_target": 1.0, "analysis": tc.ALL_PATIENTS}
    matched = pd.DataFrame([{**common, "method": "T-BD", "fa_point": "lowest_realised", "fa_value": 0.9, "d_sensitivity_short": gain,
                             "d_sensitivity_short_ci_low": low, "d_sensitivity_short_ci_high": 0.1, "d_sensitivity": 0.0,
                             "d_sensitivity_ci_low": overall_low, "d_sensitivity_ci_high": 0.02}])
    comparison = pd.DataFrame([{**common, "arm": "T-BD", "fa_per_h_arm": realised}])
    return matched, comparison


def test_primary_verdict_passes_when_every_criterion_holds():
    assert tc.primary_verdict(*verdict_inputs(), tc.Spec())["success"] is True


@pytest.mark.parametrize("change, criterion", [({"gain": 0.029}, "short_gain_at_least_min"), ({"low": 0.0}, "short_gain_ci_low_above_0"),
                                               ({"low": -0.01}, "short_gain_ci_low_above_0"), ({"realised": 1.11}, "realised_fa_per_h_within_limit"),
                                               ({"overall_low": -0.021}, "overall_ci_low_at_least_min")])
def test_primary_verdict_fails_on_each_criterion_alone(change, criterion):
    verdict = tc.primary_verdict(*verdict_inputs(**change), tc.Spec())
    assert verdict["success"] is False
    assert [k for k, v in verdict["criteria"].items() if not v] == [criterion]


@pytest.mark.parametrize("change", [{"gain": 0.03}, {"realised": 1.10}, {"overall_low": -0.02}])
def test_primary_verdict_boundaries_pass(change):
    assert tc.primary_verdict(*verdict_inputs(**change), tc.Spec())["success"] is True


def test_primary_verdict_reads_only_the_all_patient_primary_row():
    matched, comparison = verdict_inputs(gain=0.0)
    other = matched.assign(method="T-D", d_sensitivity_short=0.5, d_sensitivity_short_ci_low=0.4)
    excluded = matched.assign(analysis=tc.EXCLUDE_EVAL, d_sensitivity_short=0.5, d_sensitivity_short_ci_low=0.4)
    published = matched.assign(protocol="published", d_sensitivity_short=0.5, d_sensitivity_short_ci_low=0.4)
    assert tc.primary_verdict(pd.concat([matched, other, excluded, published]), comparison, tc.Spec())["success"] is False


def test_primary_is_tbd_and_the_ablations_are_descriptive():
    assert tc.PRIMARY_MODEL == "T-BD" and tc.Spec().models == ("T-BD", "T-B", "T-D")
    assert (tc.Spec().min_short_gain, tc.Spec().max_realised_fa, tc.Spec().min_d_overall) == (0.03, 1.10, -0.02)


def test_early_onset_is_the_decision_time_of_the_first_baseline():
    assert tc.EARLY_ONSET_S == 138
    b = tf.patient_block(np.ones((40, 1, 12)), np.arange(40), np.ones(40, bool), np.ones((40, 1), bool))
    assert np.flatnonzero(np.isfinite(b[:, 0, 0]))[0] == tc.FIRST_BASELINE_WINDOW


def test_out_dir_is_restricted():
    tc.check_out_dir(RESULTS_DIR / "temporal_c1")
    tc.check_out_dir(RESULTS_DIR / "temporal_c1_rerun")
    for bad in (RESULTS_DIR, RESULTS_DIR / "phase2", RESULTS_DIR / "short_postprocess"):
        with pytest.raises(SystemExit):
            tc.check_out_dir(bad)


def test_restrict_curve_removes_only_excluded_patients():
    curve = sf.Curve(np.array([1, 0]), np.arange(6.0).reshape(2, 3), np.arange(6.0).reshape(2, 3) / 2, np.ones((2, 3)), np.arange(3.0), np.arange(3.0), np.ones(3))
    out = tc.restrict_curve(curve, np.array([5, 7, 9]), [7])
    assert out.detected.tolist() == [[0.0, 2.0], [3.0, 5.0]]
    assert out.hours.tolist() == [1.0, 1.0]


def test_rows_assignment_keeps_exact_thresholds_through_json():
    value = 1.1234567890123456789
    rows = tc.plain_rows([{"method": "postprocessed", "protocol": "majority", "fa_target": np.float64(1.0), "fold": np.int64(3), "smooth": np.int64(3),
                           "min_duration_s": 12, "merge_gap_s": 30, "threshold": np.float64(value)}])
    back = json.loads(json.dumps(rows))
    cfg, threshold = tc.rows_assignment(back, "majority", 1.0)[3]
    assert cfg == PostProcessing(3, 12, 30) and threshold == value


# ---- causality on saved-matrix-shaped inputs -------------------------------------------

def causal_args(inputs):
    frame = inputs.frame
    return tf.base_values(inputs.c1), frame.subject_id.to_numpy(), frame.window_index.to_numpy(), frame.eligible.to_numpy(bool), inputs.valid


def test_causality_checks_pass_on_the_real_implementation(data):
    table = tc.causality_checks(*causal_args(data[0]), n_pairs=4)
    assert table.passed.all()
    assert set(table.item) == {"future_perturbation", "truncation", "past_perturbation_control", "cross_patient"}
    assert (table[table.item != "past_perturbation_control"].n_different == 0).all()
    assert (table[table.item == "past_perturbation_control"].n_different > 0).all()


def leaky_future(base, subject, window, eligible, valid):
    """A centred difference: reads the next window."""
    out = tf.temporal_features(base, subject, window, eligible, valid)
    next_row = np.r_[out[1:], out[-1:]]
    return out + next_row * 0.1


def leaky_patient(base, subject, window, eligible, valid):
    """Every window adds the recording-independent mean of all patients in the call."""
    out = tf.temporal_features(base, subject, window, eligible, valid)
    return out + float(np.nanmean(base))


def leaky_whole_recording(base, subject, window, eligible, valid):
    """A whole-recording z-score, the most common future leak."""
    out = tf.temporal_features(base, subject, window, eligible, valid)
    for s in np.unique(subject):
        rows = subject == s
        out[rows] = out[rows] - np.nanmean(base[rows])
    return out


@pytest.mark.parametrize("compute, failing", [(leaky_future, {"future_perturbation", "truncation"}),
                                              (leaky_whole_recording, {"future_perturbation", "truncation"}),
                                              (leaky_patient, {"cross_patient"})])
def test_causality_checks_catch_leaky_implementations(data, compute, failing):
    table = tc.causality_checks(*causal_args(data[0]), n_pairs=4, compute=compute)
    assert failing <= set(table[~table.passed].item)


def test_causality_control_catches_a_feature_that_ignores_the_past(data):
    def constant(base, subject, window, eligible, valid):
        out = np.ones((*base.shape[:2], tf.N_TEMPORAL), np.float32)
        return out
    table = tc.causality_checks(*causal_args(data[0]), n_pairs=1, compute=constant)
    assert not table[table.item == "past_perturbation_control"].passed.any()


# ---- gate and stages -------------------------------------------------------------------

def test_training_gate_passes_for_identical_scores(data, phase2):
    inputs, _ = data
    committed = np.load(phase2 / "predictions" / "channel_scores_C1.npy")
    rows = tc.training_gate(inputs, committed, 0, 1, FACTORY)
    assert all(r["passed"] for r in rows)


def test_training_gate_fails_for_changed_scores(data, phase2):
    inputs, _ = data
    committed = np.load(phase2 / "predictions" / "channel_scores_C1.npy").copy()
    committed[inputs.frame.fold.to_numpy() == 0] += 1e-3
    assert not all(r["passed"] for r in tc.training_gate(inputs, committed, 0, 1, FACTORY))


def test_training_gate_uses_only_the_c1_columns_and_one_fold(data, phase2, monkeypatch):
    inputs, _ = data
    seen = []
    original = tc.train_folds

    def spy(features, inputs_, folds, n_jobs, factory=None):
        seen.append((features.shape[2], list(folds)))
        return original(features, inputs_, folds, n_jobs, factory)

    monkeypatch.setattr(tc, "train_folds", spy)
    tc.training_gate(inputs, np.load(phase2 / "predictions" / "channel_scores_C1.npy"), 0, 1, FACTORY)
    assert seen == [(68, [0])]


def test_gate_evaluation_matches_the_committed_files(data, phase2):
    rows = tc.evaluation_gate(data[1], SPEC, phase2)
    assert len(rows) and all(r["passed"] for r in rows)


def test_gate_evaluation_detects_a_changed_committed_selection(data, phase2, tmp_path):
    copy = committed_copy(phase2, tmp_path / "changed")
    table = pd.read_csv(copy / "froc" / "selected.csv")
    table.loc[0, "threshold"] += 0.5
    table.to_csv(copy / "froc" / "selected.csv", index=False)
    assert not all(r["passed"] for r in tc.evaluation_gate(data[1], SPEC, copy))


def committed_copy(phase2, target):
    target.mkdir()
    (target / "froc").mkdir()
    (target / "predictions").mkdir()
    for rel in ("comparison.csv", "froc/selected.csv", "predictions/channel_scores_C1.npy", f"predictions/predictions_C1_{FEATURE_SET_NAME}.parquet"):
        (target / rel).write_bytes((phase2 / rel).read_bytes())
    return target


def test_gate_stage_trains_no_temporal_model(data, phase2, tmp_path, monkeypatch):
    inputs, annotations = data
    columns = []
    original = tc.train_folds

    def spy(features, *a, **k):
        columns.append(features.shape[2])
        return original(features, *a, **k)

    monkeypatch.setattr(tc, "train_folds", spy)
    assert stage("gate", inputs, annotations, phase2, tmp_path) == "gate_passed"
    assert columns == [68]
    assert (tmp_path / "reproduction_check.csv").exists()
    assert not (tmp_path / "predictions").exists()
    assert not (tmp_path / "pilot.json").exists()
    manifest = json.loads((tmp_path / "run_manifest.json").read_text())
    assert manifest["status"] == "gate_passed" and manifest["label"] == tc.LABEL


def test_gate_failure_stops_the_stage(data, phase2, tmp_path, monkeypatch):
    inputs, annotations = data
    monkeypatch.setattr(tc, "training_gate", lambda *a, **k: [{"kind": "c1_training", "item": "x", "actual": 1, "expected": 0, "passed": False}])
    with pytest.raises(tc.GateFailed):
        stage("gate", inputs, annotations, phase2, tmp_path)
    assert json.loads((tmp_path / "run_manifest.json").read_text())["status"] == "gate_failed"


@pytest.mark.parametrize("name", ["pilot", "train", "evaluate"])
def test_later_stages_refuse_without_a_gate(data, phase2, tmp_path, name):
    inputs, annotations = data
    with pytest.raises(SystemExit, match="gate first"):
        stage(name, inputs, annotations, phase2, tmp_path)


def test_too_many_workers_are_refused(data, phase2, tmp_path):
    inputs, annotations = data
    with pytest.raises(SystemExit, match="workers"):
        tc.run_stage("gate", inputs, annotations, SPEC, tmp_path, phase2, FakeGuard(tmp_path), n_jobs=4, factory=FACTORY)


@pytest.mark.parametrize("guard_args, reason", [({"free": 2.5 * GIB}, "start level"), ({"swap": 7 * GIB}, "swap"), ({"others": ["python -m modeling.x"]}, "another modeling job")])
def test_safeguards_stop_before_any_work(data, phase2, tmp_path, guard_args, reason):
    inputs, annotations = data
    out = stage("gate", inputs, annotations, phase2, tmp_path, FakeGuard(tmp_path, **guard_args))
    assert out == "stopped"
    assert reason in json.loads((tmp_path / "run_manifest.json").read_text())["stopped_by"]
    assert not (tmp_path / "reproduction_check.csv").exists()


def test_frozen_feature_specification_is_enforced(data, phase2, tmp_path, monkeypatch):
    inputs, annotations = data
    monkeypatch.setattr(tf, "GUARD_WINDOWS", 5)
    with pytest.raises(SystemExit, match="changed"):
        stage("gate", inputs, annotations, phase2, tmp_path)


def test_fold_checkpoint_round_trip_and_damage_detection(tmp_path):
    guard = FakeGuard(tmp_path)
    scores = np.arange(6.0, dtype=np.float32).reshape(3, 2)
    tc.store_fold(tmp_path, "fp", "T-BD", 0, scores, 1.5, 10, guard)
    loaded, info = tc.load_fold(tmp_path, "fp", "T-BD", 0, 3)
    assert np.array_equal(loaded, scores) and info["n_train_rows"] == 10
    with pytest.raises(SystemExit):
        tc.load_fold(tmp_path, "other", "T-BD", 0, 3)
    with pytest.raises(SystemExit):
        tc.load_fold(tmp_path, "fp", "T-BD", 0, 4)
    tc._fold_path(tmp_path, "T-BD", 0).write_bytes(b"damaged")
    with pytest.raises(SystemExit):
        tc.load_fold(tmp_path, "fp", "T-BD", 0, 3)


def test_training_rows_do_not_depend_on_the_temporal_columns(data):
    """Same usable rows and caps as C1: the NaN temporal cells never change which rows are trained on."""
    inputs, _ = data
    frame = inputs.frame
    usable = (inputs.labels >= 0) & inputs.valid & training_mask(frame).to_numpy()[:, None]
    temporal = tc.temporal_block(inputs)
    assert usable.sum() > 0
    assert np.isnan(temporal[usable]).any()                 # warm-up windows are still training rows


def test_temporal_block_never_uses_the_held_out_fold_labels(data):
    inputs, _ = data
    baseline = tc.temporal_block(inputs)
    changed = tc.Inputs(inputs.frame.assign(label=1 - inputs.frame.label), inputs.c1, inputs.valid, 1 - inputs.labels, inputs.hashes)
    assert np.array_equal(tc.temporal_block(changed), baseline, equal_nan=True)


@pytest.fixture(scope="module")
def full_run(data, phase2, tmp_path_factory):
    inputs, annotations = data
    out = tmp_path_factory.mktemp("full")
    results = [stage(s, inputs, annotations, phase2, out) for s in ("gate", "pilot", "train", "evaluate")]
    return out, results


def test_stages_run_in_order(full_run):
    assert full_run[1] == ["gate_passed", "pilot_complete", "train_complete", "complete"]


def test_full_run_outputs_and_label(full_run):
    out, _ = full_run
    for name in ("reproduction_check.csv", "pilot.json", "selected.csv", "committed_c1.csv", "comparison.csv", "matched_fa.csv", "duration_bins.csv", "onset_bins.csv",
                 "per_fold.csv", "per_patient.csv", "patient_influence.csv", "primary_verdict.json", "summary.md", "cv_auroc.csv"):
        assert (out / name).exists(), name
    assert tc.LABEL in (out / "summary.md").read_text()
    assert "NOT strictly nested" in tc.LABEL
    assert (pd.read_csv(out / "comparison.csv").stage == tc.LABEL).all()


def test_full_run_prediction_files_keep_the_windows(full_run, data):
    out, _ = full_run
    inputs, _ = data
    for model in tc.MODEL_ORDER:
        pred = pd.read_parquet(out / "predictions" / f"predictions_{model}.parquet")
        assert list(pred.columns) == PREDICTION_COLUMNS
        assert len(pred) == len(inputs.frame)
        assert np.isfinite(pred.score[pred.eligible]).all()


def test_full_run_has_one_primary_row_and_ablations_are_never_primary(full_run):
    out, _ = full_run
    comparison = pd.read_csv(out / "comparison.csv")
    primary = comparison[comparison.primary]
    assert len(primary) == 1 and primary.arm.iloc[0] == "T-BD" and primary.analysis.iloc[0] == tc.ALL_PATIENTS
    assert set(comparison[comparison.arm != "T-BD"].role) == {"descriptive ablation"}
    assert set(comparison.reference) == {"C1"}


def test_full_run_has_every_patient_analysis(full_run):
    out, _ = full_run
    comparison = pd.read_csv(out / "comparison.csv")
    assert set(comparison.analysis) == {tc.ALL_PATIENTS, tc.EXCLUDE_EVAL, tc.EXCLUDE_TOP, tc.EXCLUDE_CONTAMINATED, tc.EXCLUDE_SELECTION}
    assert comparison[comparison.analysis != tc.ALL_PATIENTS].post_hoc.all()
    matched = pd.read_csv(out / "matched_fa.csv")
    assert set(matched.analysis) == set(comparison.analysis)
    assert set(matched.fa_point) >= {"lowest_realised", "1", "0.5"}


def test_committed_c1_is_reported_separately_and_unchanged(full_run, phase2):
    out, _ = full_run
    committed = pd.read_csv(out / "committed_c1.csv")
    reference = pd.read_csv(phase2 / "comparison.csv").iloc[0]
    assert committed.model.iloc[0] == "C1 committed (Phase 2)"
    assert committed.sensitivity_arm.iloc[0] == pytest.approx(reference.sensitivity_arm)
    assert committed.sensitivity_short_arm.iloc[0] == pytest.approx(reference.sensitivity_short_arm)
    assert committed.fa_per_h_arm.iloc[0] == pytest.approx(reference.fa_per_h_arm)


def test_committed_c1_is_not_selected_again_on_all_patients(full_run):
    out, _ = full_run
    assert "C1" not in set(pd.read_csv(out / "selected.csv").run)
    assert "C1__without_patient" in set(pd.read_csv(out / "selected.csv").run)


def test_a_complete_run_is_not_overwritten(full_run, data, phase2):
    inputs, annotations = data
    out, _ = full_run
    with pytest.raises(SystemExit, match="complete run"):
        stage("evaluate", inputs, annotations, phase2, out)


def test_stage_resumes_from_checkpoints(data, phase2, tmp_path, monkeypatch):
    inputs, annotations = data
    assert stage("gate", inputs, annotations, phase2, tmp_path) == "gate_passed"
    assert stage("pilot", inputs, annotations, phase2, tmp_path) == "pilot_complete"
    calls = []
    original = tc.train_folds

    def spy(features, inputs_, folds, n_jobs, factory=None):
        calls.append((features.shape[2], list(folds)))
        return original(features, inputs_, folds, n_jobs, factory)

    monkeypatch.setattr(tc, "train_folds", spy)
    assert stage("train", inputs, annotations, phase2, tmp_path) == "train_complete"
    assert (104, [0]) not in calls          # the pilot's fold is not trained twice
    assert sum(len(f) for c, f in calls if c == 104) == 4
