"""Synthetic tests of the Phase 3 Stage 1 pilot. No real features are read and no EEG file is opened."""

import json
import sys
import threading
import time
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.svm import SVC

from helsinki.preprocessing import BIPOLAR_NAMES
from helsinki.spike_features import SPIKE_COLUMNS
from modeling import hp_pilot as hp
from modeling.common import FEATURE_SET_2, RESULTS_DIR
from modeling.events import postprocess_grid
from modeling.models import get_models, predict_scores
from modeling.phase2_features import AGGREGATED
from modeling.run_experiments import PREDICTION_COLUMNS

STRIDE = 6


# ---- synthetic data ------------------------------------------------------------------

def _arm_inputs(arm="A1", development=True, windows=24):
    """Four patients per fold; column/feature 0 holds the patient's fold so a model's training rows can be inspected."""
    folds_used = hp.DEV_FOLDS if development else (0, *hp.DEV_FOLDS)
    rng = np.random.default_rng(0)
    subject, folds = [], []
    for fold in folds_used:
        for patient in range(4):
            subject += [100 * (fold + 1) + patient] * windows
            folds += [fold] * windows
    subject, folds = np.array(subject), np.array(folds)
    n = len(subject)
    y = (np.arange(n) % 3 == 0).astype(int)
    shared = dict(subject_id=subject, folds=folds, trainable=np.ones(n, bool), eligible=np.ones(n, bool), development=development)
    if arm == "A1":
        x = rng.normal(size=(n, 4)) + y[:, None]
        return hp.ArmInputs("A1", matrix=np.c_[folds.astype(float), x], labels=y, valid=None, **shared)
    x = rng.normal(size=(n, 18, 5)).astype(np.float32)
    x[:, :, 0] = folds[:, None]
    labels = np.repeat(y[:, None], 18, axis=1).astype(np.int8)
    x[:, :, 1:] += labels[:, :, None]
    return hp.ArmInputs("C1", matrix=x, labels=labels, valid=np.ones((n, 18), bool), **shared)


def _table(inputs):
    n = len(inputs.subject_id)
    start = pd.Series(inputs.subject_id).groupby(inputs.subject_id).cumcount().to_numpy() * float(STRIDE)
    return pd.DataFrame({"subject_id": inputs.subject_id, "start_s": start, "end_s": start + 12,
                         "label": np.zeros(n, int), "eligible": True, "fold": inputs.folds})


class Recorder:
    """A stand-in model that reports the fold values it was trained on."""
    seen: set = set()

    def fit(self, X, y):
        Recorder.seen = set(np.unique(np.asarray(X)[:, 0]).astype(int).tolist())
        self.classes_ = np.array([0, 1])
        return self

    def decision_function(self, X):
        return np.zeros(len(X))


def _guard(tmp_path, free=10.0, swap=1.0, others=(), limits=hp.GuardLimits(), clock=None, on_stop=lambda: None):
    kwargs = {} if clock is None else {"clock": clock}
    return hp.ResourceGuard(tmp_path, limits, free_gb=lambda: free, swap_gb=lambda: swap, others=lambda: list(others),
                            on_stop=on_stop, **kwargs)


def _no_stop_guard(tmp_path):
    return _guard(tmp_path)


# ---- configurations and gamma --------------------------------------------------------

def test_five_planned_configs():
    assert [(c.name, c.C, c.gamma_multiplier) for c in hp.CONFIGS] == [
        ("c1p0_gscale", 1.0, 1.0), ("c0p3_gscale", 0.3, 1.0), ("c3p0_gscale", 3.0, 1.0),
        ("c1p0_g0p3", 1.0, 0.3), ("c3p0_g0p3", 3.0, 0.3)]
    assert hp.DEV_FOLDS == (1, 2, 3, 4) and hp.RESERVED_FOLD == 0 and hp.ARMS == ("A1", "C1")


def test_default_config_is_the_phase2_svc():
    ours = hp.make_svc(hp.DEFAULT_CONFIG)
    theirs = get_models()["SVC"]
    assert ours.max_negatives == theirs.max_negatives and ours.random_state == theirs.random_state
    a, b = ours.estimator.named_steps["model"], theirs.estimator.named_steps["model"]
    assert type(a) is SVC and a.get_params() == b.get_params() and a.gamma == "scale" and a.C == 1.0


def test_default_config_scores_match_the_phase2_svc_exactly():
    rng = np.random.default_rng(1)
    y = (np.arange(200) % 4 == 0).astype(int)
    X = rng.normal(size=(200, 6)) + y[:, None]
    ours = predict_scores(hp.make_svc(hp.DEFAULT_CONFIG).fit(X, y), X)
    theirs = predict_scores(get_models()["SVC"].fit(X, y), X)
    assert (ours == theirs).all()


@pytest.mark.parametrize("name, multiplier", [("c1p0_g0p3", 0.3), ("c3p0_g0p3", 0.3)])
def test_gamma_is_multiplier_times_sklearn_scale_of_the_training_matrix(name, multiplier):
    rng = np.random.default_rng(2)
    y = (np.arange(300) % 3 == 0).astype(int)
    X = rng.normal(size=(300, 8)) + y[:, None]
    X[:, 3] = 7.0                                     # a constant column makes the scaled variance < 1
    X[::10, 5] = np.nan                               # imputed inside the pipeline
    config = next(c for c in hp.CONFIGS if c.name == name)
    fitted = hp.make_svc(config).fit(X, y)
    pipeline = fitted.estimator_
    transformed = pipeline[:-1].transform(X)
    sklearn_scale = SVC(kernel="rbf", gamma="scale").fit(transformed, y)._gamma
    model = pipeline.named_steps["model"]
    assert model.gamma_ == pytest.approx(multiplier * sklearn_scale, rel=1e-12)
    assert model.svc_.gamma == model.gamma_
    assert model.gamma_ != pytest.approx(multiplier / X.shape[1], rel=1e-3)      # not the 0.3 / n_features shortcut


def test_gamma_is_learned_from_training_rows_after_negative_subsampling():
    rng = np.random.default_rng(3)
    y = np.r_[np.ones(30, int), np.zeros(200, int)]
    X = rng.normal(size=(230, 5))
    config = hp.SvcConfig("x", 1.0, 0.3)
    estimator = hp.NegativeSubsampler(hp.make_svc(config).estimator, max_negatives=50, random_state=0).fit(X, y)
    assert estimator.n_fit_samples_ == 80
    pipeline = estimator.estimator_
    keep = np.sort(np.r_[np.flatnonzero(y == 1),
                         np.random.default_rng(0).choice(np.flatnonzero(y == 0), 50, replace=False)])
    transformed = pipeline[:-1].transform(X[keep])
    assert pipeline.named_steps["model"].gamma_ == pytest.approx(0.3 / (X.shape[1] * transformed.var()), rel=1e-12)


def test_zero_variance_training_matrix_is_refused():
    with pytest.raises(ValueError, match="zero variance"):
        hp.ScaledGammaSVC().fit(np.zeros((6, 2)), np.array([0, 1, 0, 1, 0, 1]))


# ---- exploratory label and protected outputs -----------------------------------------

def test_pilot_is_labelled_exploratory():
    assert "EXPLORATORY" in hp.__doc__ and "not fully nested" in hp.__doc__
    assert "EXPLORATORY" in hp.EXPLORATORY_NOTICE and "not fully nested" in hp.EXPLORATORY_NOTICE
    assert hp.ANALYSIS_LABEL == "exploratory_not_nested"


@pytest.mark.parametrize("target", [RESULTS_DIR / "phase2", RESULTS_DIR, RESULTS_DIR / "hp_pilot_other",
                                    RESULTS_DIR / "hp_pilot" / ".." / "phase2"])
def test_outputs_cannot_leave_results_hp_pilot(target):
    with pytest.raises(SystemExit, match="refusing"):
        hp.check_out_dir(target)


def test_outputs_inside_results_hp_pilot_are_allowed():
    assert hp.check_out_dir(RESULTS_DIR / "hp_pilot" / "x") == (RESULTS_DIR / "hp_pilot" / "x").resolve()


def test_module_opens_no_eeg():
    source = Path(hp.__file__).read_text().lower()
    for forbidden in ("read_raw", ".edf", "edf_path", "raw_dir", "helsinki.io", "brctl"):
        assert forbidden not in source


# ---- patient separation --------------------------------------------------------------

def test_shared_patient_is_refused():
    inputs = _arm_inputs()
    inputs.subject_id[inputs.folds == 1] = inputs.subject_id[inputs.folds == 2][0]
    with pytest.raises(AssertionError, match="both training and held-out"):
        hp.assert_patient_separated(inputs, 1)


def test_reserved_fold_in_development_code_is_refused():
    inputs = _arm_inputs()
    inputs.folds[inputs.subject_id == inputs.subject_id[0]] = hp.RESERVED_FOLD
    with pytest.raises(AssertionError, match="reserved fold"):
        hp.assert_patient_separated(inputs, 1)


def test_reserved_fold_is_removed_with_rows_in_step():
    df = pd.DataFrame({"fold": [0, 1, 2, 3, 4, 0], "x": range(6)})
    out, array = hp.restrict_to_development(df, np.arange(6) * 10)
    assert out.x.tolist() == [1, 2, 3, 4] and array.tolist() == [10, 20, 30, 40] and out.index.tolist() == [0, 1, 2, 3]


def test_missing_inner_fold_is_refused():
    with pytest.raises(ValueError, match="exactly folds"):
        hp.restrict_to_development(pd.DataFrame({"fold": [0, 1, 2]}))


def test_patient_in_two_folds_is_refused():
    with pytest.raises(ValueError, match="more than one fold"):
        hp.check_fold_structure(np.array([1, 1, 2]), np.array([1, 2, 2]))


@pytest.mark.parametrize("arm", ["A1", "C1"])
@pytest.mark.parametrize("fold", hp.DEV_FOLDS)
def test_each_fit_sees_only_the_other_inner_folds(arm, fold):
    scores, _, _ = hp.score_fold(_arm_inputs(arm), fold, Recorder)
    assert Recorder.seen == set(hp.DEV_FOLDS) - {fold}
    assert len(scores) == 4 * 24


def test_imputer_and_scaler_are_fitted_without_held_out_rows():
    inputs = _arm_inputs()
    inputs.matrix[inputs.folds == 1, 1] = 1e6                  # would dominate the scaler if it leaked in
    fitted = []

    def factory():
        model = hp.make_svc(hp.DEFAULT_CONFIG)
        fitted.append(model)
        return model

    hp.score_fold(inputs, 1, factory)
    assert fitted[0].estimator_.named_steps["scale"].mean_[1] < 100


def _processed(folder, n_per=12):
    """A tiny processed folder with the real column names; patient 1 is in fold 0, patients 2-5 in folds 1-4."""
    folder.mkdir()
    subject = np.repeat(np.arange(1, 6), n_per)
    n = len(subject)
    window = np.tile(np.arange(n_per), 5)
    rng = np.random.default_rng(0)
    table = pd.DataFrame({"subject_id": subject, "window_index": window, "start_s": window * 6.0, "end_s": window * 6.0 + 12,
                          "label": (window % 2).astype(int), "eligible": True, "unusable": False})
    table = pd.concat([table, pd.DataFrame(rng.normal(size=(n, len(FEATURE_SET_2))), columns=FEATURE_SET_2)], axis=1)
    table.to_parquet(folder / "feature_table.parquet")
    pd.DataFrame(rng.normal(size=(n, len(SPIKE_COLUMNS))), columns=SPIKE_COLUMNS).to_parquet(folder / "spike_window_features.parquet")
    table[["subject_id", "window_index"]].to_parquet(folder / "channel_index.parquet")
    np.save(folder / "channel_features.npy", rng.normal(size=(n, 18, 58)).astype(np.float32))
    np.save(folder / "spike_channel_features.npy", rng.normal(size=(n, 18, 10)).astype(np.float32))
    np.save(folder / "channel_valid.npy", np.ones((n, 18), bool))
    return pd.DataFrame({"subject_id": [1, 2, 3, 4, 5], "fold": [0, 1, 2, 3, 4]})


def test_load_removes_fold_zero_before_channel_labels(tmp_path, monkeypatch):
    folds = _processed(tmp_path / "p")
    seizures = pd.DataFrame([{"subject_id": s, "start_s": 0.0, "stop_s": 30.0, **{c: 1 for c in BIPOLAR_NAMES}} for s in (1, 2)])
    received = {}
    real = hp.channel_labels

    def spy(df, sheet):
        received["windows"], received["sheet"] = set(df.subject_id), set(sheet.subject_id)
        return real(df, sheet)

    monkeypatch.setattr(hp, "load_channel_annotations", lambda: (seizures, seizures.iloc[0:0]))
    monkeypatch.setattr(hp, "channel_labels", spy)
    table, inputs = hp.load_arm_inputs(hp.ARMS, tmp_path / "p", development=True, folds_table=folds)
    assert 1 not in received["windows"] and 1 not in received["sheet"]
    assert 1 not in set(table.subject_id) and set(table.fold) == set(hp.DEV_FOLDS)
    assert inputs["A1"].matrix.shape == (48, len(AGGREGATED["A1"])) and inputs["C1"].matrix.shape == (48, 18, 68)
    assert inputs["C1"].valid.shape == (48, 18) and list(table.columns) == [c for c in PREDICTION_COLUMNS if c != "score"]


def test_loading_opens_no_eeg(tmp_path, monkeypatch):
    import mne

    def fail(*_, **__):
        raise AssertionError("an EEG file was opened")

    monkeypatch.setattr(mne.io, "read_raw_edf", fail)
    folds = _processed(tmp_path / "p")
    sheet = pd.DataFrame(columns=["subject_id", "start_s", "stop_s", *BIPOLAR_NAMES])
    monkeypatch.setattr(hp, "load_channel_annotations", lambda: (sheet, sheet))
    hp.load_arm_inputs(hp.ARMS, tmp_path / "p", development=True, folds_table=folds)


# ---- reproduction gate ---------------------------------------------------------------

def _saved(scores):
    return pd.DataFrame({"subject_id": [1, 1], "start_s": [0.0, 6.0], "end_s": [12.0, 18.0], "label": [0, 1],
                         "eligible": [True, True], "score": scores})


def test_reproduction_passes_within_tolerance_in_any_row_order():
    result = hp.compare_with_saved(_saved([0.2, 1.0])[::-1], _saved([0.2, 1.0 + 5e-7]))
    assert result["passed"] and result["same_windows_labels_eligibility"]


def test_reproduction_fails_beyond_tolerance_or_on_different_windows():
    assert not hp.compare_with_saved(_saved([0.2, 1.0]), _saved([0.2, 1.1]))["passed"]
    other = _saved([0.2, 1.0]).assign(label=[0, 0])
    result = hp.compare_with_saved(_saved([0.2, 1.0]), other)
    assert not result["passed"] and not result["same_windows_labels_eligibility"]


def test_reproduce_arm_writes_only_the_comparison(tmp_path):
    inputs = _arm_inputs("A1", development=False)
    table = _table(inputs)
    saved_dir = tmp_path / "saved"
    saved_dir.mkdir()
    scores, _, _ = hp.score_fold(inputs, hp.REPRODUCTION_FOLD, partial(hp.make_svc, hp.DEFAULT_CONFIG))
    table[inputs.folds == hp.REPRODUCTION_FOLD].assign(score=scores).to_parquet(saved_dir / "predictions_A1_phase2.parquet")
    result = hp.reproduce_arm(inputs, table, tmp_path, saved_dir)
    assert result["passed"] and not {"auroc", "auprc", "sensitivity"} & set(result)
    assert [p.name for p in (tmp_path / "reproduce").iterdir()] == ["A1.json"]


def test_training_requires_a_passed_reproduction(tmp_path):
    with pytest.raises(SystemExit, match="did not pass"):
        hp.require_reproduction(tmp_path, ["A1"])
    hp.atomic_write_text(tmp_path / "reproduce" / "A1.json", json.dumps({"passed": False}))
    with pytest.raises(SystemExit, match="did not pass"):
        hp.require_reproduction(tmp_path, ["A1"])
    hp.atomic_write_text(tmp_path / "reproduce" / "A1.json", json.dumps({"passed": True}))
    hp.require_reproduction(tmp_path, ["A1"])


# ---- resumability --------------------------------------------------------------------

def test_saved_unit_is_complete(tmp_path):
    hp.save_unit(tmp_path, "A1", "cfg", 1, np.arange(4.0), {"seconds": 1})
    assert hp.unit_complete(tmp_path, "A1", "cfg", 1, 4)
    assert not hp.unit_complete(tmp_path, "A1", "cfg", 1, 5)          # wrong length
    assert not hp.unit_complete(tmp_path, "A1", "other", 1, 4)


@pytest.mark.parametrize("damage", ["no_marker", "no_scores", "truncated", "bad_marker", "nan", "other_unit"])
def test_partial_or_damaged_units_do_not_count(tmp_path, damage):
    hp.save_unit(tmp_path, "A1", "cfg", 1, np.arange(4.0), {"seconds": 1})
    scores, marker = hp.unit_paths(tmp_path, "A1", "cfg", 1)
    if damage == "no_marker":
        marker.unlink()
    elif damage == "no_scores":
        scores.unlink()
    elif damage == "truncated":
        scores.write_bytes(scores.read_bytes()[:20])
    elif damage == "bad_marker":
        marker.write_text("{not json")
    elif damage == "nan":
        np.save(scores, np.array([0.0, np.nan, 1.0, 2.0]))
    else:
        marker.write_text(json.dumps({"arm": "A1", "config": "cfg", "fold": 2}))
    assert not hp.unit_complete(tmp_path, "A1", "cfg", 1, 4)


def test_failed_write_leaves_no_final_file(tmp_path, monkeypatch):
    def fail(*_):
        raise OSError("disk full")

    monkeypatch.setattr(hp.os, "replace", fail)
    with pytest.raises(OSError):
        hp.atomic_write_text(tmp_path / "x.json", "{}")
    assert not (tmp_path / "x.json").exists()


def test_interrupted_training_resumes_without_refitting(tmp_path, monkeypatch):
    inputs = {"A1": _arm_inputs("A1")}
    configs = hp.CONFIGS[:2]
    real, calls = hp.score_fold, []

    def interrupted(arm_inputs, fold, factory):
        if len(calls) == 5:
            raise KeyboardInterrupt
        calls.append((factory.args[0].name, fold))
        return real(arm_inputs, fold, factory)

    monkeypatch.setattr(hp, "score_fold", interrupted)
    with pytest.raises(KeyboardInterrupt):
        hp.train(inputs, tmp_path, _no_stop_guard(tmp_path), n_jobs=1, configs=configs)
    first = list(calls)
    assert len(first) == 5

    resumed = []

    def counted(arm_inputs, fold, factory):
        resumed.append((factory.args[0].name, fold))
        return real(arm_inputs, fold, factory)

    monkeypatch.setattr(hp, "score_fold", counted)
    assert hp.train(inputs, tmp_path, _no_stop_guard(tmp_path), n_jobs=1, configs=configs) == 3
    assert not set(first) & set(resumed) and len(set(first) | set(resumed)) == 8
    assert hp.train(inputs, tmp_path, _no_stop_guard(tmp_path), n_jobs=1, configs=configs) == 0


def test_resumed_scores_equal_an_uninterrupted_run(tmp_path):
    inputs = {"C1": _arm_inputs("C1")}
    hp.train(inputs, tmp_path / "a", _guard_dir(tmp_path / "a"), n_jobs=1, configs=hp.CONFIGS[:1], folds=(1, 2))
    hp.train(inputs, tmp_path / "b", _guard_dir(tmp_path / "b"), n_jobs=1, configs=hp.CONFIGS[:1], folds=(1,))
    hp.train(inputs, tmp_path / "b", _guard_dir(tmp_path / "b"), n_jobs=1, configs=hp.CONFIGS[:1], folds=(1, 2))
    for fold in (1, 2):
        a = np.load(hp.unit_paths(tmp_path / "a", "C1", hp.CONFIGS[0].name, fold)[0])
        b = np.load(hp.unit_paths(tmp_path / "b", "C1", hp.CONFIGS[0].name, fold)[0])
        assert (a == b).all()


def _guard_dir(path):
    path.mkdir(exist_ok=True)
    return _guard(path)


def test_incomplete_units_block_assembly_and_finished_ones_assemble(tmp_path):
    inputs = _arm_inputs("A1")
    table = _table(inputs)
    with pytest.raises(SystemExit, match="not finished"):
        hp.assemble_predictions(table, tmp_path, "A1", "cfg")
    for fold in hp.DEV_FOLDS:
        hp.save_unit(tmp_path, "A1", "cfg", fold, np.full((table.fold == fold).sum(), float(fold)), {})
    out = hp.assemble_predictions(table, tmp_path, "A1", "cfg")
    assert list(out.columns) == PREDICTION_COLUMNS and set(out.fold) == set(hp.DEV_FOLDS)
    assert (out.score == out.fold).all() and len(out) == len(table)


def _manifest_inputs(tmp_path):
    processed, annotations, saved = tmp_path / "p", tmp_path / "ann", tmp_path / "s"
    for folder in (processed, annotations, saved):
        folder.mkdir()
    for name in hp.PROCESSED_FILES:
        (processed / name).write_text("x")
    (annotations / "a.csv").write_text("1")
    (tmp_path / "folds.csv").write_text("f")
    for arm in hp.ARMS:
        (saved / f"predictions_{arm}_phase2.parquet").write_text("x")
    return processed, annotations, tmp_path / "folds.csv", saved


def test_manifest_allows_an_identical_resume_and_refuses_a_change(tmp_path):
    paths = _manifest_inputs(tmp_path)
    out = tmp_path / "out"
    out.mkdir()
    hp.check_or_write_manifest(out, hp.build_manifest(*paths))
    hp.check_or_write_manifest(out, hp.build_manifest(*paths))
    (paths[1] / "a.csv").write_text("changed")
    with pytest.raises(SystemExit, match="refusing to resume"):
        hp.check_or_write_manifest(out, hp.build_manifest(*paths))


def test_manifest_records_settings_and_the_exploratory_label(tmp_path):
    manifest = hp.build_manifest(*_manifest_inputs(tmp_path))
    assert manifest["analysis"] == "exploratory_not_nested" and manifest["reserved_fold"] == 0
    assert [c["name"] for c in manifest["configs"]] == [c.name for c in hp.CONFIGS]


def test_sweep_is_not_repeated_when_its_parts_exist(tmp_path, monkeypatch):
    for path in hp.sweep_paths(tmp_path, "k"):
        hp.atomic_write_text(path, "x\n1\n")

    def fail(*_):
        raise AssertionError("repeated")

    monkeypatch.setattr(hp, "run_model", fail)
    hp.sweep_unit("k", None, None, None, tmp_path)


# ---- resource guard ------------------------------------------------------------------

@pytest.mark.parametrize("free, swap, others, message", [
    (4.9, 1.0, (), "free disk"), (10.0, 2.6, (), "swap"), (10.0, 1.0, (123,), "other modeling")])
def test_preflight_refuses(tmp_path, free, swap, others, message):
    with pytest.raises(hp.GuardStopped, match=message):
        _guard(tmp_path, free, swap, others).preflight()
    assert message in json.loads((tmp_path / "stopped.json").read_text())["reason"]


def test_preflight_passes_at_the_limits_and_clears_an_earlier_stop(tmp_path):
    (tmp_path / "stopped.json").write_text("{}")
    _guard(tmp_path, 5.0, 2.5).preflight()
    assert not (tmp_path / "stopped.json").exists()


def test_preflight_refuses_when_resources_cannot_be_read(tmp_path):
    def broken():
        raise OSError("no sysctl")

    guard = hp.ResourceGuard(tmp_path, free_gb=lambda: 10.0, swap_gb=broken, others=list, on_stop=lambda: None)
    with pytest.raises(hp.GuardStopped, match="could not read"):
        guard.preflight()


@pytest.mark.parametrize("free, swap, message", [(1.49, 1.0, "free disk"), (10.0, 6.01, "swap")])
def test_poll_stops_on_disk_or_swap(tmp_path, free, swap, message):
    assert message in _guard(tmp_path, free, swap).poll_once()


def test_poll_continues_at_the_limits(tmp_path):
    assert _guard(tmp_path, 1.5, 6.0).poll_once() is None


def test_poll_stops_when_a_batch_runs_too_long(tmp_path):
    now = [0.0]
    guard = _guard(tmp_path, clock=lambda: now[0])
    guard.set_batch("A1/x", 600.0)
    now[0] = 600.0
    assert guard.poll_once() is None
    now[0] = 600.5
    assert "batch A1/x exceeded" in guard.poll_once()
    guard.clear_batch()
    assert guard.poll_once() is None


def test_batch_limits_are_the_planned_ones():
    assert hp.BATCH_LIMIT_S == {"A1": 600.0, "C1": 1500.0}
    limits = hp.GuardLimits()
    assert (limits.start_min_free_gb, limits.start_max_swap_gb, limits.min_free_gb, limits.max_swap_gb,
            limits.max_total_s, limits.poll_s) == (5.0, 2.5, 1.5, 6.0, 10800.0, 5.0)


def test_total_time_adds_up_across_restarts(tmp_path):
    now = [0.0]
    limits = hp.GuardLimits(max_total_s=100.0)
    first = _guard(tmp_path, limits=limits, clock=lambda: now[0])
    now[0] = 90.0
    assert first.poll_once() is None
    now[0] = 1000.0
    second = _guard(tmp_path, limits=limits, clock=lambda: now[0])
    assert second.elapsed_s() == pytest.approx(90.0)
    now[0] = 1011.0
    assert "total time" in second.poll_once()


def test_preflight_refuses_when_the_total_time_is_already_used(tmp_path):
    (tmp_path / "resources.csv").write_text("elapsed_s,free_gb,swap_gb,batch,batch_s\n100.5,9,1,,0\n")
    with pytest.raises(hp.GuardStopped, match="total limit"):
        _guard(tmp_path, limits=hp.GuardLimits(max_total_s=100.0), clock=lambda: 0.0).preflight()


def test_elapsed_skips_a_line_cut_off_by_a_stop(tmp_path):
    path = tmp_path / "resources.csv"
    path.write_text("elapsed_s,free_gb,swap_gb,batch,batch_s\n12.5,9.0,1.0,,0.0\n50.0,9.")
    assert hp.prior_elapsed_s(path) == 12.5
    assert hp.prior_elapsed_s(tmp_path / "none.csv") == 0.0


def test_watchdog_thread_stops_the_run_and_records_why(tmp_path):
    free = iter([10.0, 10.0, 1.0, 1.0, 1.0, 1.0])
    stopped = threading.Event()
    guard = hp.ResourceGuard(tmp_path, hp.GuardLimits(poll_s=0.01), free_gb=lambda: next(free), swap_gb=lambda: 1.0,
                             others=list, on_stop=stopped.set)
    with guard:
        assert stopped.wait(5)
    assert "free disk" in guard.stop_reason
    assert "free disk" in json.loads((tmp_path / "stopped.json").read_text())["reason"]
    assert (tmp_path / "resources.csv").read_text().count("\n") >= 3


def test_watchdog_stops_when_resources_cannot_be_read(tmp_path):
    def broken():
        raise OSError("no sysctl")

    stopped = threading.Event()
    guard = hp.ResourceGuard(tmp_path, hp.GuardLimits(poll_s=0.01), free_gb=lambda: 10.0, swap_gb=broken, others=list,
                             on_stop=stopped.set)
    with guard:
        assert stopped.wait(5)
    assert "could not read" in guard.stop_reason


def test_watchdog_ends_quietly_after_a_normal_run(tmp_path):
    stopped = threading.Event()
    guard = hp.ResourceGuard(tmp_path, hp.GuardLimits(poll_s=0.01), free_gb=lambda: 10.0, swap_gb=lambda: 1.0, others=list,
                             on_stop=stopped.set)
    with guard:
        pass
    assert not stopped.is_set() and not guard._thread.is_alive()


@pytest.mark.parametrize("text, expected", [("total = 2048.00M  used = 973.94M  free = 1074.06M", 973.94 / 1024),
                                            ("vm.swapusage: total = 8.00G  used = 1.50G  free = 6.50G", 1.5)])
def test_swap_parsing(text, expected):
    assert hp.parse_swap_used_gb(text) == pytest.approx(expected)


def test_swap_parsing_refuses_unknown_output():
    with pytest.raises(ValueError, match="cannot read"):
        hp.parse_swap_used_gb("nothing useful")


def test_other_modeling_processes_are_python_only():
    ps = ("10 /venv/bin/python -m modeling.phase2_evaluate --arms A1\n"
          "11 /opt/Python.app/Contents/MacOS/Python -m modeling.hp_pilot --train\n"
          "12 /bin/bash -c python -m modeling.phase2_evaluate\n"
          "13 /opt/Python -m joblib.externals.loky.backend.popen_loky_posix\n"
          "14 /venv/bin/python3.13 -B -m modeling.run_convlstm\n")
    assert hp.find_modeling_processes(ps, own_pid=11) == [10, 14]


def test_stop_kills_workers_but_spares_the_resource_tracker():
    ps = ("1 0 launchd\n100 1 python -m modeling.hp_pilot\n101 100 python -m joblib.loky popen_loky_posix\n"
          "102 100 python -m joblib.loky.backend.resource_tracker\n103 101 python child\n200 1 unrelated\n")
    assert hp.worker_descendants(ps, 100) == [101, 103]


def test_terminate_run_kills_workers_removes_temp_and_exits(tmp_path, monkeypatch):
    temporary = tmp_path / hp.TEMP_DIR
    temporary.mkdir()
    killed, exits = [], []
    monkeypatch.setattr(hp.subprocess, "run", lambda *a, **k: type("R", (), {"stdout": f"7 {hp.os.getpid()} worker\n"})())
    monkeypatch.setattr(hp.os, "kill", lambda pid, sig: killed.append((pid, sig)))
    monkeypatch.setattr(hp.os, "_exit", exits.append)
    hp.terminate_run(tmp_path)
    assert killed == [(7, hp.signal.SIGKILL)] and exits == [hp.GUARD_EXIT_CODE] and not temporary.exists()


GUARD_SCRIPT = """
import os, sys, time
from pathlib import Path
from joblib import delayed
from modeling import hp_pilot as hp

out = Path(sys.argv[1])

def sleeper(index):
    (out / f"worker{index}.pid").write_text(str(os.getpid()))
    time.sleep(120)

began = time.monotonic()
free = lambda: 10.0 if len(list(out.glob("worker*.pid"))) < 2 else 1.0
guard = hp.ResourceGuard(out, hp.GuardLimits(poll_s=0.1), free_gb=free, swap_gb=lambda: 1.0, others=list)
with guard:
    hp.run_tasks([delayed(sleeper)(i) for i in range(2)], 2, out)
sys.exit(0)
"""


def _alive(pid):
    try:
        hp.os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def test_guard_kills_real_workers_and_exits_with_the_stop_code(tmp_path):
    env = {**hp.os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    done = hp.subprocess.run([sys.executable, "-c", GUARD_SCRIPT, str(tmp_path)], cwd=Path(hp.__file__).parents[1],
                             env=env, capture_output=True, text=True, timeout=90)
    assert done.returncode == hp.GUARD_EXIT_CODE, done.stderr
    pids = [int(p.read_text()) for p in tmp_path.glob("worker*.pid")]
    assert len(pids) == 2
    deadline = time.monotonic() + 10
    while any(_alive(pid) for pid in pids) and time.monotonic() < deadline:
        time.sleep(0.1)
    assert not any(_alive(pid) for pid in pids)
    assert "free disk" in json.loads((tmp_path / "stopped.json").read_text())["reason"]
    assert not (tmp_path / hp.TEMP_DIR).exists()


def test_real_parallel_workers_save_resumable_units(tmp_path):
    inputs = {"A1": _arm_inputs("A1")}
    assert hp.train(inputs, tmp_path, _no_stop_guard(tmp_path), n_jobs=2, configs=hp.CONFIGS[:2]) == 8
    assert hp.train(inputs, tmp_path, _no_stop_guard(tmp_path), n_jobs=2, configs=hp.CONFIGS[:2]) == 0
    assert not (tmp_path / hp.TEMP_DIR).exists()


def test_main_refuses_more_than_four_workers_and_other_output_folders():
    with pytest.raises(SystemExit, match="between 1 and 4"):
        hp.main(["--train", "--n-jobs", "5"])
    with pytest.raises(SystemExit, match="refusing"):
        hp.main(["--train", "--out-dir", str(RESULTS_DIR / "phase2")])


# ---- reporting -----------------------------------------------------------------------

def _tables(detected, short_detected, patient16_detected=0):
    table = pd.DataFrame({"subject_id": [5, 16, 20], "n_false_alarms_protocol": [1, 8, 1], "hours_protocol": [2.0, 4.0, 2.0],
                          "n_events": [10, 10, 10], "n_detected": [detected, patient16_detected, detected],
                          "n_events_short": [4, 8, 4], "n_detected_short": [short_detected, patient16_detected, short_detected]})
    rows = []
    for sid, n_det in zip(table.subject_id, table.n_detected):
        for i in range(10):
            rows.append({"event_row": sid * 100 + i, "subject_id": sid, "fold": 1 + int(sid == 16), "duration_s": 30 if i < 4 else 90,
                         "detected": i < n_det, "latency_s": 6.0})
    patients = table[["subject_id", "n_false_alarms_protocol", "hours_protocol"]].assign(fold=[1, 2, 3])
    return {"table": table, "events": pd.DataFrame(rows), "patients": patients}


def test_patient_16_is_removed_from_events_false_alarms_and_hours():
    reduced = hp.without_patient(_tables(5, 2, 9))
    assert 16 not in set(reduced["table"].subject_id) | set(reduced["events"].subject_id) | set(reduced["patients"].subject_id)
    rates = hp.pooled_rates(reduced["table"])
    assert rates["sensitivity"] == 0.5 and rates["sensitivity_short"] == 0.5 and rates["fa_per_h"] == 0.5
    assert rates["n_events"] == 20 and rates["n_events_short"] == 8


def test_with_and_without_patient_16_are_different_comparisons():
    config, default = _tables(6, 3, 0), _tables(5, 2, 8)
    everyone = hp.compare_tables(config, default, n_boot=50)
    without = hp.compare_tables(hp.without_patient(config), hp.without_patient(default), n_boot=50)
    assert everyone["d_sensitivity"] == pytest.approx((12 - 18) / 30)
    assert without["d_sensitivity"] == pytest.approx(0.1)
    assert everyone["n_events"] == 30 and without["n_events"] == 20


def _gate_row(d=0.0, short=0.0, fa=1.0):
    return {"d_sensitivity": d, "d_sensitivity_short": short, "fa_per_h_config": fa}


GOOD = pd.Series([0.1, 0.1, 0.0, -0.1])
BAD = pd.Series([0.1, -0.1, -0.1, 0.0])


@pytest.mark.parametrize("row, without, overall, short, expected", [
    (_gate_row(d=0.03), _gate_row(), GOOD, BAD, True),                           # overall route
    (_gate_row(d=0.029), _gate_row(), GOOD, BAD, False),                         # below the overall gain
    (_gate_row(d=0.05), _gate_row(), BAD, BAD, False),                           # too few folds not worse
    (_gate_row(d=0.05, fa=1.11), _gate_row(), GOOD, GOOD, False),                # over the FA/h budget
    (_gate_row(d=-0.01, short=0.05), _gate_row(d=-0.01, short=0.05), BAD, GOOD, True),   # short route, at its limits
    (_gate_row(d=-0.02, short=0.08), _gate_row(short=0.08), BAD, GOOD, False),   # overall fell too far
    (_gate_row(short=0.08), _gate_row(short=0.02), BAD, GOOD, False),            # short gain vanishes without patient 16
    (_gate_row(short=0.08), _gate_row(d=-0.02, short=0.08), BAD, GOOD, False),   # overall falls without patient 16
    (_gate_row(short=0.08), _gate_row(short=0.08), BAD, BAD, False),             # short gain in too few folds
])
def test_gate(row, without, overall, short, expected):
    assert hp.gate_decision(row, without, overall, short)["gate_passed"] is expected


def test_fold_gains_restrict_short_events_to_under_60_s():
    def events(detected):
        return pd.DataFrame({"fold": [1, 1, 2, 2], "duration_s": [30, 90, 30, 90], "detected": detected})

    config, default = events([True, False, False, True]), events([False, True, False, False])
    assert hp.fold_gains(config, default, short=True).tolist() == [1.0, 0.0]
    assert hp.fold_gains(config, default, short=False).tolist() == [0.0, 0.5]


def test_per_fold_rows_report_overall_and_short():
    out = hp.per_fold_rows(_tables(5, 2, 0))
    assert set(out.columns) >= {"fold", "sensitivity", "sensitivity_short", "fa_per_h"}
    assert out.loc[out.fold == 2, "sensitivity"].item() == 0.0


# ---- synthetic end to end ------------------------------------------------------------

def _synthetic_predictions(seed):
    """Two patients per inner fold, including patient 16, with a seizure scored higher than background."""
    rng = np.random.default_rng(seed)
    rows, annotations = [], {}
    subjects = {1: (2, 3), 2: (5, 6), 3: (8, 9), 4: (16, 12)}
    for fold, members in subjects.items():
        for sid in members:
            ann = np.zeros((3, 1200))
            ann[:, 120:160] = 1                     # a short seizure
            ann[:, 500:700] = 1                     # a long seizure
            annotations[sid] = ann
            for w in range(190):
                start = w * STRIDE
                seizure = (start < 160 and start + 12 > 120) or (start < 700 and start + 12 > 500)
                rows.append({"subject_id": sid, "start_s": float(start), "end_s": float(start + 12), "label": int(seizure),
                             "eligible": True, "score": float(rng.normal(1.5 if seizure else 0.0, 1.0)), "fold": fold})
    return pd.DataFrame(rows)[PREDICTION_COLUMNS], annotations


def _phase2_signature():
    folders = [RESULTS_DIR / "phase2"]
    files = sorted(p for folder in folders for p in folder.rglob("*") if p.is_file())
    files += sorted(RESULTS_DIR.glob("predictions_*.parquet"))
    return {str(p): (p.stat().st_size, p.stat().st_mtime_ns) for p in files}


def test_evaluation_runs_end_to_end_on_synthetic_scores_and_leaves_phase2_alone(tmp_path, monkeypatch):
    before = _phase2_signature()
    configs = hp.CONFIGS[:2]
    for index, config in enumerate(configs):
        predictions, annotations = _synthetic_predictions(index)
        hp.atomic_to_parquet(hp.predictions_path(tmp_path, "A1", config.name), predictions)
    monkeypatch.setattr(hp, "load_all_annotations", lambda subjects: {s: annotations[s] for s in subjects})
    grid = postprocess_grid((1, 3), (0, 12), (0,))
    comparison = hp.evaluate(tmp_path, ("A1",), configs, n_jobs=1, n_boot=20, grid=grid)

    assert len(comparison) == 2 * 2 * 2                                   # protocols x FA/h targets x patient sets
    assert set(comparison.patient_set) == {"all", "without_patient_16"} and (comparison.analysis == "exploratory_not_nested").all()
    assert set(comparison.protocol) == {"majority", "published"} and set(comparison.fa_target) == {1.0, 0.5}
    primary = comparison[(comparison.protocol == "majority") & (comparison.fa_target == 1.0) & (comparison.patient_set == "all")]
    assert primary.gate_passed.notna().all()
    assert comparison[comparison.patient_set == "without_patient_16"].gate_passed.isna().all()
    everyone, without = (comparison[comparison.patient_set == name].n_events.iloc[0] for name in ("all", "without_patient_16"))
    assert everyone - without == 2

    summary = (tmp_path / "summary.md").read_text()
    assert "EXPLORATORY" in summary and "not fully nested" in summary
    for name in ("comparison.csv", "per_patient.csv", "per_fold.csv", "froc/selected.csv", "froc/operating_points.csv"):
        assert (tmp_path / name).exists()
    selected = pd.read_csv(tmp_path / "froc" / "selected.csv")
    assert set(selected.fold) == set(hp.DEV_FOLDS)
    assert not (tmp_path / hp.TEMP_DIR).exists()
    assert _phase2_signature() == before


def test_evaluation_refuses_missing_predictions_or_the_reserved_fold(tmp_path, monkeypatch):
    configs = hp.CONFIGS[:1]
    with pytest.raises(SystemExit, match="run --train first"):
        hp.evaluate(tmp_path, ("A1",), configs, n_jobs=1, n_boot=5)
    predictions, _ = _synthetic_predictions(0)
    hp.atomic_to_parquet(hp.predictions_path(tmp_path, "A1", configs[0].name), predictions.assign(fold=0))
    with pytest.raises(AssertionError, match="reserved fold"):
        hp.evaluate(tmp_path, ("A1",), configs, n_jobs=1, n_boot=5)


def test_full_training_path_on_synthetic_data(tmp_path):
    inputs = {arm: _arm_inputs(arm) for arm in hp.ARMS}
    assert hp.train(inputs, tmp_path, _no_stop_guard(tmp_path), n_jobs=1, configs=hp.CONFIGS, folds=hp.DEV_FOLDS) == 40
    for arm in hp.ARMS:
        table = _table(inputs[arm])
        for config in hp.CONFIGS:
            out = hp.assemble_predictions(table, tmp_path, arm, config.name)
            assert set(out.fold) == set(hp.DEV_FOLDS) and np.isfinite(out.score).all()
