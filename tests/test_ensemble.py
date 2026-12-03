import numpy as np
import pandas as pd
import pytest

from modeling.ensemble import (KEY_COLUMNS, MODELS, align, choose, ensemble_score, fit_normalizers, model_input,
                               nested_scores, run_ensemble)
from modeling.events import BASELINE, PostProcessing, build_timeline, match, smooth_scores


def _ann(n_seconds, **marks):
    ann = np.zeros((3, n_seconds))
    for e, spans in marks.items():
        for a, b in spans:
            ann["ABC".index(e), a:b] = 1
    return ann


def _cohort(seed=0, n_subjects=10, n_windows=30, n_folds=5):
    """Aligned table for MODELS: seizure windows score higher; SVC gives margins, the others probabilities."""
    rng = np.random.default_rng(seed)
    rows, anns = [], {}
    for s in range(1, n_subjects + 1):
        onset = 6 * int(rng.integers(5, 18))
        anns[s] = _ann(6 * n_windows + 6, A=[(onset, onset + 40)], B=[(onset, onset + 40)])
        start = np.arange(n_windows) * 6.0
        label = ((start >= onset) & (start + 12 <= onset + 40)).astype(int)
        signal = label + rng.normal(0, 0.6, n_windows)
        rows.append(pd.DataFrame({"subject_id": s, "start_s": start, "end_s": start + 12, "label": label,
                                  "eligible": True, "fold": s % n_folds,
                                  "ConvLSTM": 1 / (1 + np.exp(-3 * signal)),
                                  "SVC": 2 * signal - 1 + rng.normal(0, 0.3, n_windows),
                                  "RF": 1 / (1 + np.exp(-(signal + rng.normal(0, 0.5, n_windows))))}))
    return pd.concat(rows, ignore_index=True), anns


# ---- alignment --------------------------------------------------------------------

def _preds(df, model):
    return df[KEY_COLUMNS].assign(score=df[model])


def test_align_matches_windows_regardless_of_row_order():
    df, _ = _cohort()
    out = None
    for m in MODELS:
        out = align(out, _preds(df, m).sample(frac=1, random_state=1), m)
    expected = df.sort_values(["subject_id", "start_s"]).reset_index(drop=True)
    pd.testing.assert_frame_equal(out[KEY_COLUMNS + list(MODELS)], expected[KEY_COLUMNS + list(MODELS)])


@pytest.mark.parametrize("change", ["drop", "label", "fold", "eligible", "duplicate"])
def test_align_rejects_mismatched_windows(change):
    df, _ = _cohort()
    first = align(None, _preds(df, "ConvLSTM"), "ConvLSTM")
    other = _preds(df, "SVC")
    if change == "drop":
        other = other.iloc[1:]
    elif change == "duplicate":
        other = pd.concat([other, other.iloc[:1]])
    else:
        other.loc[0, change] = {"label": 1 - other.label[0], "fold": other.fold[0] + 1,
                                "eligible": not other.eligible[0]}[change]
    with pytest.raises(ValueError):
        align(first, other, "SVC")


# ---- normalisation and strategies -------------------------------------------------

def test_svc_margins_are_not_logit_transformed():
    np.testing.assert_allclose(model_input("SVC", [-3, 0, 2.5]), [-3, 0, 2.5])
    np.testing.assert_allclose(model_input("RF", [0.5]), [0.0])
    assert np.isfinite(model_input("ConvLSTM", [0.0, 1.0])).all()     # clipped, not infinite


def test_strategies_put_models_on_a_common_scale():
    df, _ = _cohort()
    norm = fit_normalizers(df, np.ones(len(df), bool))
    for strategy in ("calibrated", "rank", "vote2"):
        s = ensemble_score(df, norm, strategy)
        assert ((s >= 0) & (s <= 1)).all()
    # Rescaling SVC's margins changes neither ranks nor (up to the tiny regularisation) calibrated probabilities.
    scaled = df.assign(SVC=10 * df.SVC + 5)
    norm_scaled = fit_normalizers(scaled, np.ones(len(df), bool))
    for strategy, atol in (("calibrated", 1e-3), ("rank", 0), ("vote2", 0)):
        np.testing.assert_allclose(ensemble_score(scaled, norm_scaled, strategy), ensemble_score(df, norm, strategy),
                                   atol=atol)


def test_vote2_is_at_least_two_of_three_models():
    df = pd.DataFrame({"ConvLSTM": [0.9, 0.9, 0.1, 0.1], "SVC": [2.0, -2.0, 2.0, -2.0], "RF": [0.1, 0.9, 0.9, 0.1]})
    norm = {m: {"reference": np.sort(v), "a": 1.0, "b": 0.0}
            for m, v in {"ConvLSTM": [0.1, 0.9], "SVC": [-2.0, 2.0], "RF": [0.1, 0.9]}.items()}
    # Percentile 1.0 = above the model's own cut; three rows have two models up, the last none.
    assert ensemble_score(df, norm, "vote2").tolist() == [1.0, 1.0, 1.0, 0.5]
    assert ensemble_score(df, norm, "rank").tolist() == pytest.approx([5 / 6, 5 / 6, 5 / 6, 0.5])


def test_normalizers_use_only_the_fit_rows():
    df, _ = _cohort()
    fit = (df.fold != 0).to_numpy()
    norm = fit_normalizers(df, fit)
    changed = df.copy()
    changed.loc[~fit, "SVC"] = 100.0                   # test-fold scores and labels changed
    changed.loc[~fit, "label"] = 1 - changed.loc[~fit, "label"]
    norm2 = fit_normalizers(changed, fit)
    for m in MODELS:
        np.testing.assert_array_equal(norm[m]["reference"], norm2[m]["reference"])
        assert (norm[m]["a"], norm[m]["b"]) == pytest.approx((norm2[m]["a"], norm2[m]["b"]))


@pytest.mark.parametrize("strategy", ["calibrated", "rank", "vote2"])
def test_nested_scores_never_use_the_outer_fold(strategy):
    df, _ = _cohort()
    outer = 2
    base = nested_scores(df, strategy, outer)
    changed = df.copy()
    rows = df.fold == outer
    changed.loc[rows, ["ConvLSTM", "RF"]] = 0.99
    changed.loc[rows, "SVC"] = 50.0
    changed.loc[rows, "label"] = 1 - changed.loc[rows, "label"]
    after = nested_scores(changed, strategy, outer)
    np.testing.assert_allclose(after[~rows.to_numpy()], base[~rows.to_numpy()])   # other folds: unchanged


@pytest.mark.parametrize("strategy", ["calibrated", "rank", "vote2"])
def test_each_fold_is_normalised_without_itself_and_without_the_outer_fold(strategy):
    df, _ = _cohort()
    scores = nested_scores(df, strategy, outer_fold=0)
    for g in range(5):
        fit = ~df.fold.isin([0, g]).to_numpy()          # for g == 0: every fold but 0
        rows = (df.fold == g).to_numpy()
        np.testing.assert_allclose(scores[rows], ensemble_score(df[rows], fit_normalizers(df, fit), strategy))


# ---- causal behaviour -------------------------------------------------------------

def test_ensemble_score_of_a_window_uses_only_that_window():
    df, _ = _cohort()
    norm = fit_normalizers(df, np.ones(len(df), bool))
    for strategy in ("calibrated", "rank", "vote2"):
        full = ensemble_score(df, norm, strategy)
        changed = df.copy()
        changed.loc[5:, list(MODELS)] = changed.loc[5:, list(MODELS)].to_numpy()[::-1]
        np.testing.assert_allclose(ensemble_score(changed, norm, strategy)[:5], full[:5])


@pytest.mark.parametrize("seed", range(3))
def test_ensemble_alarms_before_t_do_not_depend_on_later_windows(seed):
    df, anns = _cohort(seed=seed, n_subjects=1, n_folds=1)
    norm = fit_normalizers(df, np.ones(len(df), bool))
    cfg = PostProcessing(3, 12, 12)

    def alarms(rows):
        pred = rows[KEY_COLUMNS].assign(score=ensemble_score(rows, norm, "rank"))
        tl, events = build_timeline(smooth_scores(pred, cfg.smooth), anns)
        return match(tl, 0.7, len(events), cfg.min_duration_s, cfg.merge_gap_s)["det_alarm_s"]

    for cut in (60, 120):
        early = alarms(df[df.end_s <= cut])
        assert early[early <= cut].tolist() == [a for a in alarms(df) if a <= cut]


# ---- choosing and evaluating ------------------------------------------------------

def test_choose_prefers_sensitivity_then_fewer_false_alarms_then_simpler():
    def rows(strategy, cfg, fa, det):
        return {"strategy": strategy, "smooth": cfg.smooth, "min_duration_s": cfg.min_duration_s,
                "merge_gap_s": cfg.merge_gap_s, "threshold": 0.5, "hours": 1.0, "n_events": 10, "n_detected": det,
                "n_false_alarms": fa, "n_false_alarms_lenient": 0, "background_s": 100, "flagged_background_s": 0,
                "n_events_unevaluable": 0, "n_missed": 0, "n_detections": 0, "n_bridging": 0}
    pp = PostProcessing(3, 12, 0)
    counts = pd.DataFrame([rows("rank", BASELINE, 0.5, 6), rows("vote2", BASELINE, 0.2, 6), rows("calibrated", pp, 2, 9)])
    best = choose(counts, 1.0)
    assert (best["strategy"], best["config"]) == ("vote2", BASELINE)    # calibrated exceeds 1 FA/h; vote2 fewer FA


def test_run_ensemble_choice_ignores_the_held_out_folds_labels_and_scores():
    df, anns = _cohort(seed=3)
    configs = [BASELINE, PostProcessing(3, 12, 0)]
    selected, _, events, _ = run_ensemble(df, anns, configs, fa_targets=(20.0,), strategies=("rank", "vote2"))
    changed = df.copy()
    rows = changed.fold == 0
    changed.loc[rows, "SVC"] = -changed.loc[rows, "SVC"]
    moved = {s: (np.roll(a, 60, axis=1) if s % 5 == 0 else a) for s, a in anns.items()}
    selected2, _, _, _ = run_ensemble(changed, moved, configs, fa_targets=(20.0,), strategies=("rank", "vote2"))
    cols = ["method", "strategy", "config", "threshold"]
    pd.testing.assert_frame_equal(selected[selected.fold == 0][cols].reset_index(drop=True),
                                  selected2[selected2.fold == 0][cols].reset_index(drop=True))
    assert set(events.method) >= {"ensemble best", "ensemble best + postprocessing"}


def test_run_ensemble_detects_clear_seizures():
    df, anns = _cohort(seed=4)
    clean = df.assign(ConvLSTM=df.label * 0.98 + 0.01, SVC=df.label * 4.0 - 2.0, RF=df.label * 0.9 + 0.05)
    _, counts, _, _ = run_ensemble(clean, anns, [BASELINE], fa_targets=(1.0,), strategies=("rank",))
    total = pd.DataFrame(counts).query("method == 'ensemble best'")[["n_detected", "n_events", "n_false_alarms"]].sum()
    assert total.n_detected == total.n_events and total.n_false_alarms == 0


@pytest.mark.parametrize("cfg", [BASELINE, PostProcessing(3, 12, 30)])
def test_total_counts_equal_summed_fold_counts(cfg):
    from modeling.ensemble import total_counts
    from modeling.events import COUNT_COLUMNS, fold_counts
    df, anns = _cohort(seed=5)
    pred = df[KEY_COLUMNS].assign(score=df.RF)
    tl, events = build_timeline(smooth_scores(pred, cfg.smooth), anns)
    tl = tl.subset(tl.fold != 0)
    for t in (0.3, 0.6, 0.9):
        m = match(tl, t, len(events), cfg.min_duration_s, cfg.merge_gap_s)
        expected = fold_counts(tl, events, m).sum()
        got = total_counts(tl, events, m)
        assert {c: got[c] for c in COUNT_COLUMNS} == pytest.approx(expected[COUNT_COLUMNS].to_dict())


def test_svc_reference_uses_raw_scores_and_the_same_selection():
    df, anns = _cohort(seed=6)
    np.testing.assert_array_equal(nested_scores(df, "SVC", 0), df.SVC.to_numpy())
    selected, _, _, held = run_ensemble(df, anns, [BASELINE], fa_targets=(5.0,), strategies=("rank",))
    assert {"SVC", "ensemble rank", "ensemble best"} <= set(selected.method)
    assert (selected[selected.method == "ensemble best"].strategy == "rank").all()   # best excludes the reference
    np.testing.assert_array_equal(held["SVC"], df.SVC.to_numpy())
