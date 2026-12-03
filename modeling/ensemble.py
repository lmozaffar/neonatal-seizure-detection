"""Ensembles of the ConvLSTM, SVC and RF held-out predictions, evaluated at event level.

    .venv/bin/python -m modeling.ensemble                          # set 2, <= 1 and <= 0.5 FA/h
    .venv/bin/python -m modeling.ensemble --smoothing 1 3 --min-durations 0 18 --merge-gaps 0 30   # smaller grid

Reuses modeling.events for every event definition (reference events, score
timeline, smoothing, minimum duration, merging, matching, threshold scan) and
modeling.error_analysis for the SVC operating points and per-event tables.
Retrains nothing: the inputs are results/predictions_<model>_<set>.parquet.

Strategies (one score per window; each model is first put on a common scale,
so SVC margins are never averaged with probabilities)
  calibrated  mean of Platt-calibrated probabilities. Per model, a logistic
              regression of the label on its score (the logit of a probability;
              SVC's margin as is), fit on training-mask windows of the
              normalisation folds.
  rank        mean of percentiles: each score's position among the model's
              eligible-window scores of the normalisation folds.
  vote2       median of the three percentiles. It is >= q exactly when at least
              2 of the 3 models are at or above their own q-th percentile, so a
              threshold on it is "at least two models flag the window".

Leakage (nested by fold). Each fold's predictions come from models that never
saw that fold. For held-out fold f:
  * fold f's windows are normalised with parameters fit on the other 4 folds;
  * strategy, postprocessing (the modeling.events grid) and threshold are chosen
    on the other 4 folds, each of them normalised with parameters fit on the
    remaining 3 (never f, never itself), so the choice sees scores normalised
    the way f's will be;
  * fold f's scores and labels are used only to evaluate.
Choices use modeling.events.scan_down on the 4 folds' summed counts (the lofo
rule) and rank candidates by sensitivity, then lower FA/h, then the simpler
strategy and configuration.

Threshold grid. GRID_QUANTILES are log-spaced over the top 30% of the 4 folds'
scores (tail share 0.3 down to 1e-4, ~8% steps). modeling.events.QUANTILES steps
by 2% below the top 2%, which for these scores jumps from ~0.1 to ~2 FA/h and
would leave the 1 FA/h budget unused. SVC is re-run through the same selection
code and grid ("SVC", "SVC + postprocessing"), so the comparison is like for like;
the earlier SVC operating points from results/events/postprocess/ are reported
too, as "SVC, earlier grid".

Causality. A window's ensemble score uses only the three models' scores of that
window, so it is available at the window's end like any single model's;
smoothing, minimum duration and merging then follow modeling.events unchanged.

Methods reported (held out, per fold choices, both FA/h targets)
  SVC[ + postprocessing]               raw SVC margins through the same code and grid (the reference)
  SVC, earlier grid[ + postprocessing] the operating points of the postprocessing experiment
  ensemble <strategy>[ + postprocessing]  strategy fixed, the rest chosen per fold
  ensemble best[ + postprocessing]     strategy chosen per fold as well (the headline)

Outputs in --out-dir (default results/events/ensemble/):
  selected.csv      per method, target and held-out fold: strategy, configuration, threshold, other-fold results
  results.csv       held-out results per method and target (actual FA/h, even above the target)
  duration.csv      held-out sensitivity by seizure duration
  events.csv        one row per method, target and reference event
  curves.csv        descriptive held-out threshold sweeps (normalised with other folds only)
  matched.csv       ensemble vs SVC at the other's actual held-out FA/h, read off the sweeps
  ensemble_curves.png, ensemble_comparison.png, ensemble_duration.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from modeling.error_analysis import DURATION_LABELS, event_table, operating_points, timelines_for
from modeling.events import (BASELINE, COUNT_COLUMNS, FA_TARGETS, MARGIN_MODELS, MERGE_GAPS_S, MIN_DURATIONS_S,
                             OUT_DIR, SMOOTHING, PostProcessing, build_timeline, event_latencies, events_present,
                             fold_counts, load_all_annotations, match, postprocess_grid, ratios, scan_down,
                             smooth_scores)

MODELS = ("ConvLSTM", "SVC", "RF")
STRATEGIES = ("calibrated", "rank", "vote2")
KEY_COLUMNS = ["subject_id", "start_s", "end_s", "label", "eligible", "fold"]
REFERENCE = "SVC"                  # also the name of its raw-score "strategy"
LOGIT_CLIP = 1e-6
GRID_QUANTILES = 1 - np.geomspace(0.3, 1e-4, 100)   # module doc: dense over the top 30%


def load_aligned(in_dir: Path, feature_set: str, models=MODELS) -> pd.DataFrame:
    """KEY_COLUMNS plus one score column per model, one row per window; every file must hold the same windows."""
    out = None
    for model in models:
        p = pd.read_parquet(in_dir / f"predictions_{model}_{feature_set}.parquet")
        out = align(out, p, model)
    return out


def align(aligned: pd.DataFrame | None, predictions: pd.DataFrame, model: str) -> pd.DataFrame:
    """Add `predictions`' score as column `model`, after checking it has exactly the same windows."""
    p = predictions.sort_values(["subject_id", "start_s"]).reset_index(drop=True)
    if p.duplicated(["subject_id", "start_s"]).any():
        raise ValueError(f"{model}: duplicate windows")
    if aligned is None:
        return p[KEY_COLUMNS].assign(**{model: p.score.to_numpy()})
    if len(p) != len(aligned) or not p[KEY_COLUMNS].reset_index(drop=True).equals(aligned[KEY_COLUMNS]):
        raise ValueError(f"{model}: windows, labels, eligibility or folds differ from the other models")
    return aligned.assign(**{model: p.score.to_numpy()})


def model_input(model: str, score) -> np.ndarray:
    """The score on an unbounded scale: SVC margins as they are, probabilities as logits."""
    s = np.asarray(score, float)
    if model in MARGIN_MODELS:
        return s
    s = np.clip(s, LOGIT_CLIP, 1 - LOGIT_CLIP)
    return np.log(s / (1 - s))


def fit_normalizers(df: pd.DataFrame, fit_mask, models=MODELS) -> dict:
    """Per model, fit on the rows in fit_mask only: sorted eligible scores (for percentiles)
    and Platt coefficients (a, b) on training-mask windows (label 0/1, eligible)."""
    fit_mask = np.asarray(fit_mask, bool)
    eligible = df.eligible.to_numpy(bool)
    train = fit_mask & eligible & df.label.isin([0, 1]).to_numpy()
    out = {}
    for m in models:
        x = model_input(m, df[m].to_numpy())
        platt = LogisticRegression(C=1e6, max_iter=1000).fit(x[train, None], df.label.to_numpy()[train])
        out[m] = {"reference": np.sort(df[m].to_numpy()[fit_mask & eligible]),
                  "a": float(platt.coef_[0, 0]), "b": float(platt.intercept_[0])}
    return out


def ensemble_score(df: pd.DataFrame, normalizers: dict, strategy: str, models=MODELS) -> np.ndarray:
    """One score per row of df (module doc)."""
    if strategy == "calibrated":
        z = np.column_stack([normalizers[m]["a"] * model_input(m, df[m]) + normalizers[m]["b"] for m in models])
        return (1 / (1 + np.exp(-z))).mean(axis=1)
    pct = np.column_stack([np.searchsorted(normalizers[m]["reference"], df[m].to_numpy(float), side="right")
                           / len(normalizers[m]["reference"]) for m in models])
    if strategy == "rank":
        return pct.mean(axis=1)
    if strategy == "vote2":
        return np.median(pct, axis=1)
    raise ValueError(f"unknown strategy {strategy}")


def nested_scores(df: pd.DataFrame, strategy: str, outer_fold: int, models=MODELS) -> np.ndarray:
    """Scores for every row when `outer_fold` is held out (module doc): the outer fold normalised on
    the other folds, every other fold g normalised on the folds that are neither outer_fold nor g.
    strategy REFERENCE returns that model's raw scores (nothing is fit)."""
    if strategy == REFERENCE:
        return df[REFERENCE].to_numpy(float)
    fold = df.fold.to_numpy()
    scores = np.full(len(df), np.nan)
    for g in np.unique(fold):
        fit = ~np.isin(fold, [outer_fold, g])
        rows = fold == g
        scores[rows] = ensemble_score(df[rows], fit_normalizers(df, fit, models), strategy, models)
    return scores


def total_counts(tl, events, m: dict, fixed: dict | None = None) -> dict:
    """COUNT_COLUMNS summed over `tl`, equal to fold_counts(tl, events, m).sum(); the parts that do
    not depend on the detections can be passed in as `fixed` (fixed_counts) to save time."""
    fixed = fixed_counts(tl, events) if fixed is None else fixed
    fa = m["det_n_events"] == 0
    n_detected = int((m["event_detected"] & fixed["evaluable_event"]).sum())
    return {"hours": fixed["hours"], "n_events": fixed["n_events"],
            "n_events_unevaluable": fixed["n_events_unevaluable"], "n_detected": n_detected,
            "n_missed": fixed["n_events"] - n_detected, "n_detections": len(fa), "n_false_alarms": int(fa.sum()),
            "n_false_alarms_lenient": int((fa & ~m["det_ambiguous"]).sum()),
            "n_bridging": int((m["det_n_events"] > 1).sum()), "background_s": fixed["background_s"],
            "flagged_background_s": int(m["on"][fixed["background"]].sum())}


def fixed_counts(tl, events) -> dict:
    present = events_present(tl, len(events))
    evaluable_event = present & (events.evaluable_s.to_numpy() > 0)
    background = np.flatnonzero(tl.evaluable & (tl.event < 0) & ~tl.ambiguous)
    return {"hours": tl.evaluable.sum() / 3600, "evaluable_event": evaluable_event,
            "n_events": int(evaluable_event.sum()), "n_events_unevaluable": int((present & ~evaluable_event).sum()),
            "background": background, "background_s": len(background)}


def counts_by_config(tl, events, configs, thresholds) -> pd.DataFrame:
    """Summed COUNT_COLUMNS of `tl` per configuration (same smoothing as tl) and threshold."""
    fixed = fixed_counts(tl, events)
    rows = []
    for cfg in configs:
        for t in thresholds:
            m = match(tl, t, len(events), cfg.min_duration_s, cfg.merge_gap_s)
            rows.append({"smooth": cfg.smooth, "min_duration_s": cfg.min_duration_s, "merge_gap_s": cfg.merge_gap_s,
                         "threshold": t, **total_counts(tl, events, m, fixed)})
    return pd.DataFrame(rows)


def choose(counts: pd.DataFrame, fa_target: float, strategies=(*STRATEGIES, REFERENCE)) -> dict:
    """Best (strategy, configuration, threshold) on summed other-fold counts: each candidate's threshold
    by scan_down, then highest sensitivity, lower FA/h, earlier strategy, simpler configuration."""
    candidates = []
    for (strategy, k, d, g), c in counts.groupby(["strategy", "smooth", "min_duration_s", "merge_gap_s"]):
        best = scan_down(c, fa_target)
        candidates.append({"strategy": strategy, "config": PostProcessing(int(k), int(d), int(g)),
                           "threshold": float(best.threshold), "other_sensitivity": float(best.sensitivity),
                           "other_fa_per_h": float(best.fa_per_h)})
    return min(candidates, key=lambda c: (-c["other_sensitivity"], c["other_fa_per_h"],
                                          list(strategies).index(c["strategy"]), c["config"]))


def method_scopes(strategies):
    """(method name, series allowed, postprocessing allowed) for the reference and every ensemble method;
    "best" chooses among the ensemble strategies only."""
    out = []
    for scope in [REFERENCE, *strategies, "best"]:
        allowed = list(strategies) if scope == "best" else [scope]
        name = REFERENCE if scope == REFERENCE else f"ensemble {scope}"
        for pp in (False, True):
            out.append((name + (" + postprocessing" if pp else ""), allowed, pp))
    return out


def held_out_rows(tl, events, fold, cfg, threshold, method, target):
    """(counts row, per-event rows) of one held-out fold at (cfg, threshold)."""
    test = tl.subset(tl.fold == fold)
    m = match(test, threshold, len(events), cfg.min_duration_s, cfg.merge_gap_s)
    counts = fold_counts(test, events, m).sum().to_dict()
    lat = event_latencies(events, m, events_present(test, len(events)))
    ev = event_table({cfg.smooth: tl}, events, {fold: (cfg, threshold)})
    key = {"method": method, "fa_target": target, "fold": fold}
    return {**key, **counts, "latencies": lat}, ev.assign(**key)


def run_ensemble(df: pd.DataFrame, annotations: dict, configs, fa_targets=FA_TARGETS, strategies=STRATEGIES,
                 models=MODELS, verbose=False):
    """Nested selection and held-out evaluation of every ensemble method.

    Returns (selected, counts rows, event rows, held-out normalised scores per series),
    the series being the strategies plus REFERENCE (raw SVC scores, same code and grid).
    """
    smoothings = sorted({c.smooth for c in configs})
    series = [*strategies, REFERENCE]
    held_scores = {s: np.full(len(df), np.nan) for s in series}
    selected, count_rows, event_rows = [], [], []
    for f in sorted(df.fold.unique()):
        timelines, counts = {}, []
        for s in series:
            scores = nested_scores(df, s, f, models)
            held_scores[s][df.fold.to_numpy() == f] = scores[df.fold.to_numpy() == f]
            pred = df[KEY_COLUMNS].assign(score=scores)
            for k in smoothings:
                tl, events = build_timeline(smooth_scores(pred, k), annotations)
                timelines[(s, k)] = tl
                train = tl.subset(tl.fold != f)
                thresholds = np.unique(np.quantile(train.score[train.evaluable], GRID_QUANTILES))
                counts.append(counts_by_config(train, events, [c for c in configs if c.smooth == k], thresholds)
                              .assign(strategy=s))
        counts = pd.concat(counts, ignore_index=True)
        baseline_only = (counts[["smooth", "min_duration_s", "merge_gap_s"]]
                         == [BASELINE.smooth, BASELINE.min_duration_s, BASELINE.merge_gap_s]).all(axis=1)
        for target in fa_targets:
            for method, allowed, pp in method_scopes(strategies):
                c = counts[counts.strategy.isin(allowed) & (True if pp else baseline_only)]
                ch = choose(c, target, series)
                selected.append({"method": method, "fa_target": target, "fold": int(f), "strategy": ch["strategy"],
                                 "config": ch["config"].name, "smooth": ch["config"].smooth,
                                 "min_duration_s": ch["config"].min_duration_s,
                                 "merge_gap_s": ch["config"].merge_gap_s, "threshold": ch["threshold"],
                                 "other_sensitivity": ch["other_sensitivity"], "other_fa_per_h": ch["other_fa_per_h"]})
                row, ev = held_out_rows(timelines[(ch["strategy"], ch["config"].smooth)], events, int(f),
                                        ch["config"], ch["threshold"], method, target)
                count_rows.append(row)
                event_rows.append(ev)
        if verbose:
            print(f"  fold {f} done", flush=True)
    return pd.DataFrame(selected), count_rows, pd.concat(event_rows, ignore_index=True), held_scores


def run_reference(pred: pd.DataFrame, annotations: dict, pp_dir: Path, feature_set: str, fa_targets=FA_TARGETS):
    """The SVC operating points of the postprocessing experiment (earlier grid), as count and event rows."""
    count_rows, event_rows = [], []
    for target in fa_targets:
        points = operating_points(pp_dir, REFERENCE, feature_set, target)
        timelines, events = timelines_for(pred, annotations, [c.smooth for a in points.values() for c, _ in a.values()])
        for op, method in [("baseline", f"{REFERENCE}, earlier grid"),
                           ("postprocessed", f"{REFERENCE}, earlier grid + postprocessing")]:
            for fold, (cfg, t) in points[op].items():
                row, ev = held_out_rows(timelines[cfg.smooth], events, fold, cfg, t, method, target)
                count_rows.append(row)
                event_rows.append(ev)
    return count_rows, pd.concat(event_rows, ignore_index=True)


def summarize_methods(count_rows: list[dict]) -> pd.DataFrame:
    """Held-out results per method and target: summed counts, ratios and the median latency over all folds."""
    rows = []
    df = pd.DataFrame(count_rows)
    for (method, target), g in df.groupby(["method", "fa_target"], sort=False):
        total = ratios(g[COUNT_COLUMNS].sum().to_frame().T).iloc[0].to_dict()
        lat = np.concatenate(g.latencies.to_list())
        rows.append({"method": method, "fa_target": target, **total,
                     "latency_median_s": float(np.median(lat)) if len(lat) else np.nan})
    return pd.DataFrame(rows)


def duration_table(events: pd.DataFrame) -> pd.DataFrame:
    return (events.groupby(["method", "fa_target", "duration_bin"], observed=False, sort=False)
            .agg(n_events=("detected", "size"), n_detected=("detected", "sum"))
            .assign(sensitivity=lambda d: d.n_detected / d.n_events).reset_index())


def most_common(configs: list[PostProcessing]) -> PostProcessing:
    return pd.Series(configs).value_counts().index[0]


def sweep(pred: pd.DataFrame, annotations: dict, cfg: PostProcessing) -> pd.DataFrame:
    """Descriptive all-patient threshold sweep of held-out scores at a fixed configuration."""
    tl, events = build_timeline(smooth_scores(pred, cfg.smooth), annotations)
    thresholds = np.unique(np.quantile(tl.score[tl.evaluable], GRID_QUANTILES))
    return ratios(counts_by_config(tl, events, [cfg], thresholds))


def sensitivity_at(curve: pd.DataFrame, fa_per_h: float) -> float:
    """Sensitivity of a sweep at fa_per_h, interpolated on log FA/h over the part above the FA/h peak."""
    c = curve[curve.threshold >= curve.threshold[curve.fa_per_h.idxmax()]]
    c = c[c.fa_per_h > 0].sort_values("fa_per_h")
    return float(np.interp(np.log(fa_per_h), np.log(c.fa_per_h), c.sensitivity)) if len(c) and fa_per_h > 0 \
        else np.nan


# Categorical slots: SVC keeps slot 2 (orange) as in every other chart; the ensemble
# strategies take slots 7, 6 and 4 (ConvLSTM and RF keep 1 and 3 elsewhere).
METHOD_COLORS = {"SVC": "#eb6834", "calibrated": "#6250d6", "rank": "#008300", "vote2": "#eda100"}


def _axes(n, width=4.6, height=4.3):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from modeling.plot_results import GRID, SURFACE, TEXT_MUTED
    fig, axes = plt.subplots(1, n, figsize=(width * n, height), facecolor=SURFACE, squeeze=False)
    for ax in axes[0]:
        ax.set_facecolor(SURFACE)
        ax.grid(True, color=GRID, linewidth=0.8, zorder=0)
        ax.tick_params(colors=TEXT_MUTED)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    return plt, fig, axes[0]


def plot_curves(curves: pd.DataFrame, results: pd.DataFrame, out_path: Path, fa_target: float) -> None:
    from modeling.plot_results import TEXT, TEXT_MUTED, save_with_note
    plt, fig, axes = _axes(2)
    for ax, pp in zip(axes, (False, True)):
        for name in ["SVC", *STRATEGIES]:
            c = curves[(curves.series == name) & (curves.postprocessing == pp)]
            if c.empty:
                continue
            c = c[c.threshold >= c.threshold[c.fa_per_h.idxmax()]]
            c = c[c.fa_per_h > 0].sort_values("fa_per_h")
            label = ("SVC" if name == "SVC" else f"ensemble {name}") + f" ({c.config.iloc[0]})"
            ax.plot(c.fa_per_h, 100 * c.sensitivity, color=METHOD_COLORS[name], linewidth=2, label=label, zorder=2)
        for method, marker in [(REFERENCE, "s"), ("ensemble best", "o")]:
            name = method + (" + postprocessing" if pp else "")
            r = results[(results.method == name) & np.isclose(results.fa_target, fa_target)]
            color = METHOD_COLORS["SVC"] if method == REFERENCE else TEXT
            ax.plot(r.fa_per_h, 100 * r.sensitivity, marker, markersize=9, color=color, markeredgecolor="#fcfcfb",
                    markeredgewidth=1.5, zorder=3,
                    label=f"{name}, held out: {100 * r.sensitivity.iloc[0]:.0f}% at {r.fa_per_h.iloc[0]:.2f}/h")
        ax.axvline(fa_target, color=TEXT_MUTED, linestyle=":", linewidth=1)
        ax.set_xscale("log")
        ax.set_xlim(0.05, 30)
        ax.set_ylim(0, 100)
        ax.set_xlabel("False alarms per hour (log scale)", color=TEXT)
        ax.set_title("with postprocessing" if pp else "no postprocessing", color=TEXT, loc="left", fontsize=11)
        ax.legend(frameon=False, fontsize=7, labelcolor=TEXT, loc="upper left", bbox_to_anchor=(0, -0.24))
    axes[0].set_ylabel("Seizure events detected (%)", color=TEXT)
    save_with_note(fig, out_path, f"Lines: held-out threshold sweeps (descriptive; ensemble scores normalised on other "
          f"folds only). Markers: held-out results with everything chosen on the other 4 folds for <= {fa_target:g} FA/h.")


def plot_comparison(results: pd.DataFrame, out_path: Path, fa_targets) -> None:
    from modeling.plot_results import TEXT, TEXT_MUTED, save_with_note
    methods = [REFERENCE, "ensemble best", f"{REFERENCE} + postprocessing", "ensemble best + postprocessing"]
    labels = ["SVC", "Ensemble", "SVC\n+ postproc.", "Ensemble\n+ postproc."]
    colors = [METHOD_COLORS["SVC"], TEXT, METHOD_COLORS["SVC"], TEXT]
    metrics = [("sensitivity", 100, "Seizure events detected (%)"), ("fa_per_h", 1, "False alarms per hour"),
               ("latency_median_s", 1, "Median detection latency (s)"),
               ("background_flagged_frac", 100, "Non-seizure time flagged (%)")]
    plt, fig, axes = _axes(4, width=3.4, height=3.8)
    width = 0.8 / len(fa_targets)
    for ax, (col, scale, title) in zip(axes, metrics):
        ax.grid(False, axis="x")
        for j, target in enumerate(fa_targets):
            r = results[np.isclose(results.fa_target, target)].set_index("method").reindex(methods)
            x = np.arange(len(methods)) + (j - (len(fa_targets) - 1) / 2) * width
            ax.bar(x, scale * r[col], width * 0.9, color=colors, alpha=1.0 if j == 0 else 0.45, zorder=2,
                   edgecolor="#fcfcfb", linewidth=1)
            for xi, v in zip(x, scale * r[col]):
                ax.text(xi, v, f"{v:.2g}" if col == "fa_per_h" else f"{v:.0f}" if v >= 10 else f"{v:.1f}",
                        ha="center", va="bottom", fontsize=6.5, color=TEXT_MUTED)
            if col == "fa_per_h":
                ax.axhline(target, color=TEXT_MUTED, linestyle="--" if j == 0 else ":", linewidth=1)
        ax.set_xticks(np.arange(len(methods)), labels, fontsize=7.5, color=TEXT)
        ax.set_title(title, color=TEXT, loc="left", fontsize=10)
    save_with_note(fig, out_path, "Held-out results; everything chosen on the other 4 folds. Solid bars: <= "
          f"{fa_targets[0]:g} FA/h target; faded: <= {fa_targets[-1]:g} FA/h. Dashed lines: the FA/h targets.")


def plot_duration(duration: pd.DataFrame, out_path: Path, fa_target: float) -> None:
    from modeling.plot_results import TEXT, save_with_note
    methods = [REFERENCE, "ensemble best", f"{REFERENCE} + postprocessing", "ensemble best + postprocessing"]
    colors = [METHOD_COLORS["SVC"], TEXT]
    plt, fig, axes = _axes(2)
    x = np.arange(len(DURATION_LABELS))
    for ax, pair, title in [(axes[0], methods[:2], "no postprocessing"), (axes[1], methods[2:], "with postprocessing")]:
        ax.grid(False, axis="x")
        for i, method in enumerate(pair):
            d = duration[(duration.method == method) & np.isclose(duration.fa_target, fa_target)]
            d = d.set_index("duration_bin").reindex(DURATION_LABELS)
            ax.bar(x + (i - 0.5) * 0.38, 100 * d.sensitivity, 0.36, color=colors[i], zorder=2,
                   label=method.replace(" best", ""))
        n = d.n_events.to_numpy()
        ax.set_xticks(x, [f"{lab}\n(n={int(k)})" for lab, k in zip(DURATION_LABELS, n)], fontsize=8, color=TEXT)
        ax.set_ylim(0, 100)
        ax.set_title(f"{title}, <= {fa_target:g} FA/h", color=TEXT, loc="left", fontsize=11)
        ax.set_xlabel("Seizure duration (consensus)", color=TEXT)
        ax.legend(frameon=False, fontsize=8, labelcolor=TEXT, loc="upper left")
    axes[0].set_ylabel("Seizure events detected (%)", color=TEXT)
    save_with_note(fig, out_path, "Held-out results; strategy, postprocessing and threshold chosen on the other 4 folds.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--feature-set", default="set2")
    parser.add_argument("--strategies", nargs="+", default=list(STRATEGIES), choices=list(STRATEGIES))
    parser.add_argument("--smoothing", type=int, nargs="+", default=list(SMOOTHING))
    parser.add_argument("--min-durations", type=int, nargs="+", default=list(MIN_DURATIONS_S))
    parser.add_argument("--merge-gaps", type=int, nargs="+", default=list(MERGE_GAPS_S))
    parser.add_argument("--fa-targets", type=float, nargs="+", default=list(FA_TARGETS))
    parser.add_argument("--in-dir", type=Path, default=OUT_DIR.parent)
    parser.add_argument("--pp-dir", type=Path, default=OUT_DIR / "postprocess")
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR / "ensemble")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    configs = postprocess_grid(args.smoothing, args.min_durations, args.merge_gaps)
    if BASELINE not in configs:
        raise SystemExit("the grid must include the baseline (smoothing 1, min duration 0, merge gap 0)")

    df = load_aligned(args.in_dir, args.feature_set)
    annotations = load_all_annotations(df.subject_id.unique())
    print(f"{len(df)} aligned windows | strategies {args.strategies} | {len(configs)} configurations", flush=True)

    selected, ens_counts, ens_events, held_scores = run_ensemble(df, annotations, configs, args.fa_targets,
                                                                 args.strategies, verbose=True)
    svc = df[KEY_COLUMNS].assign(score=df[REFERENCE])
    ref_counts, ref_events = run_reference(svc, annotations, args.pp_dir, args.feature_set, args.fa_targets)
    results = summarize_methods(ens_counts + ref_counts)
    events = pd.concat([ens_events, ref_events], ignore_index=True)
    duration = duration_table(events)

    # Descriptive sweeps at each series' most often chosen configuration (primary target).
    primary = args.fa_targets[0]
    curves = []
    for pp in (False, True):
        for s in [REFERENCE, *args.strategies]:
            name = REFERENCE if s == REFERENCE else f"ensemble {s}"
            sel = selected[(selected.method == name + (" + postprocessing" if pp else ""))
                           & np.isclose(selected.fa_target, primary)]
            cfg = most_common([PostProcessing(*r) for r in sel[["smooth", "min_duration_s", "merge_gap_s"]]
                               .itertuples(index=False)])
            pred = df[KEY_COLUMNS].assign(score=held_scores[s])
            curves.append(sweep(pred, annotations, cfg).assign(series=s, postprocessing=pp, config=cfg.name))
    curves = pd.concat(curves, ignore_index=True)

    matched = []
    for target in args.fa_targets:
        for pp in (False, True):
            suffix = " + postprocessing" if pp else ""
            r = results[np.isclose(results.fa_target, target)].set_index("method")
            ens, ref = r.loc["ensemble best" + suffix], r.loc[REFERENCE + suffix]
            best = selected[(selected.method == "ensemble best" + suffix) & np.isclose(selected.fa_target, target)]
            strategy = best.strategy.value_counts().index[0]
            ens_curve = curves[(curves.series == strategy) & (curves.postprocessing == pp)]
            ref_curve = curves[(curves.series == REFERENCE) & (curves.postprocessing == pp)]
            matched.append({"fa_target": target, "postprocessing": pp, "ensemble_strategy_curve": strategy,
                            "ensemble_sensitivity": ens.sensitivity, "ensemble_fa_per_h": ens.fa_per_h,
                            "svc_curve_sensitivity_at_ensemble_fa": sensitivity_at(ref_curve, ens.fa_per_h),
                            "svc_sensitivity": ref.sensitivity, "svc_fa_per_h": ref.fa_per_h,
                            "ensemble_curve_sensitivity_at_svc_fa": sensitivity_at(ens_curve, ref.fa_per_h)})
    matched = pd.DataFrame(matched)

    selected.to_csv(args.out_dir / "selected.csv", index=False)
    results.to_csv(args.out_dir / "results.csv", index=False)
    duration.to_csv(args.out_dir / "duration.csv", index=False)
    events.to_csv(args.out_dir / "events.csv", index=False)
    curves.to_csv(args.out_dir / "curves.csv", index=False)
    matched.to_csv(args.out_dir / "matched.csv", index=False)
    plot_curves(curves, results, args.out_dir / "ensemble_curves.png", primary)
    plot_comparison(results, args.out_dir / "ensemble_comparison.png", args.fa_targets)
    plot_duration(duration, args.out_dir / "ensemble_duration.png", primary)

    pd.set_option("display.width", 220)
    show = ["method", "fa_target", "sensitivity", "n_detected", "n_events", "fa_per_h", "latency_median_s",
            "background_flagged_frac"]
    print("\n" + results[show].round(4).to_string(index=False))
    print("\n" + matched.round(4).to_string(index=False))
    print("\n" + selected[selected.method.str.startswith("ensemble best")][
        ["method", "fa_target", "fold", "strategy", "config", "threshold", "other_sensitivity", "other_fa_per_h"]]
        .round(4).to_string(index=False))
    print(f"\nsaved {args.out_dir}")


if __name__ == "__main__":
    main()
