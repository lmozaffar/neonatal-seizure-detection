"""Error analysis of the event-level operating points. Descriptive: nothing is chosen or tuned here.

    .venv/bin/python -m modeling.error_analysis                  # ConvLSTM, SVC, RF on set 2, <= 1 FA/h
    .venv/bin/python -m modeling.error_analysis --fa-target 0.5

Needs results/events/postprocess/ from `python -m modeling.events --postprocess`
and reuses modeling.events for every definition (events, timeline, matching,
smoothing, minimum duration, merging). Two leakage-free operating points per model:
  baseline       no postprocessing; per test fold, the lofo threshold chosen on the
                 other 4 folds (modeling.events.lofo_choice on the baseline rows of
                 fold_curves.parquet)
  postprocessed  per test fold, the configuration and threshold in selected.csv
Both describe held-out predictions at settings chosen without the test fold.

Background percentiles. Scores are not comparable across folds or models (SVC
gives margins), so scores are expressed as percentiles of the held-out fold's own
background seconds (evaluable, neither consensus nor ambiguous). This uses the
test fold's scores and is only for description, never for choosing anything.

Analyses and outputs (in --out-dir, default results/events/error_analysis/):
  events.csv              one row per model, operating point and evaluable reference
                          event: duration bin, detected, latency, peak score, peak and
                          threshold as background percentiles, miss category
  sensitivity_by_duration.csv / .png
  missed_categories.csv, missed_scores.png
      Why missed events were missed. In order: "crossed, too short" (the score
      reached the threshold but no run lasted the minimum duration), "near miss"
      (peak >= the background 99th percentile), "elevated" (90th-99th), "low"
      (peak below the 90th percentile: the score stays background-like).
  patients.csv, false_alarm_concentration.csv, false_alarms_by_patient.png
      False alarms per patient and how concentrated they are; hot_background_frac
      is the share of a patient's background seconds above the fold's background
      99th percentile.
  model_agreement.csv, model_agreement.png
      Events detected by 0, 1, 2 or 3 of the models.
  postprocessing_steps.csv, postprocessing_events.csv, postprocessing_steps.png
      The postprocessed operating point rebuilt step by step at its chosen
      thresholds (threshold and smoothing, + minimum duration, + merging), and
      which events it gains or loses against the baseline. Merging never changes
      which seconds are flagged, so it cannot change which events are detected;
      minimum duration can only remove detections.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from modeling.events import (BASELINE, COLORS, DEFAULT_MODELS, OUT_DIR, PostProcessing, build_timeline,
                             evaluate_assignment, load_all_annotations, lofo_choice, match, per_patient,
                             smooth_scores)

DURATION_BINS = (0, 12, 30, 60, 120, np.inf)
DURATION_LABELS = ("<12 s", "12-30 s", "30-60 s", "60-120 s", ">=120 s")
MISS_CATEGORIES = ("crossed, too short", "near miss (>= p99)", "elevated (p90-p99)", "low (< p90)")
OPERATING_POINTS = ("baseline", "postprocessed")
STEPS = ("baseline", "threshold + smoothing", "+ min duration", "+ merge (selected)")
KEYS = ["smooth", "min_duration_s", "merge_gap_s"]


# ---- operating points and timelines -----------------------------------------------

def operating_points(pp_dir: Path, model: str, feature_set: str, fa_target: float):
    """{"baseline": {fold: (config, threshold)}, "postprocessed": {...}} from the postprocessing outputs."""
    fc = pd.read_parquet(pp_dir / "fold_curves.parquet")
    fc = fc[(fc.model == model) & (fc.feature_set == feature_set)
            & (fc[KEYS] == [BASELINE.smooth, BASELINE.min_duration_s, BASELINE.merge_gap_s]).all(axis=1)]
    base = lofo_choice(fc, fa_target).threshold
    sel = pd.read_csv(pp_dir / "selected.csv")
    sel = sel[(sel.model == model) & (sel.feature_set == feature_set) & np.isclose(sel.fa_target, fa_target)]
    if base.empty or sel.empty:
        raise SystemExit(f"no postprocessing results for {model} {feature_set} at {fa_target} FA/h; "
                         "run `python -m modeling.events --postprocess` first")
    return {"baseline": {int(f): (BASELINE, float(t)) for f, t in base.items()},
            "postprocessed": {int(r.fold): (PostProcessing(int(r.smooth), int(r.min_duration_s), int(r.merge_gap_s)),
                                            float(r.threshold)) for r in sel.itertuples()}}


def timelines_for(predictions: pd.DataFrame, annotations, smoothings) -> tuple[dict, pd.DataFrame]:
    """{smooth: Timeline} and the reference events (identical for every smoothing)."""
    timelines = {}
    for k in sorted(set(smoothings)):
        timelines[k], events = build_timeline(smooth_scores(predictions, k), annotations)
    return timelines, events


def background_scores(tl) -> np.ndarray:
    """Sorted scores of evaluable seconds that are neither consensus nor ambiguous."""
    return np.sort(tl.score[tl.evaluable & (tl.event < 0) & ~tl.ambiguous])


def percentile_of(sorted_background: np.ndarray, values) -> np.ndarray:
    """Share of background seconds scoring strictly below each value."""
    return np.searchsorted(sorted_background, np.asarray(values, float), side="left") / len(sorted_background)


# ---- per-event table --------------------------------------------------------------

def duration_bin(duration_s) -> pd.Categorical:
    return pd.cut(np.asarray(duration_s, float), DURATION_BINS, right=False, labels=DURATION_LABELS)


def miss_category(detected, peak_score, threshold, peak_pct) -> np.ndarray:
    """"detected" or one of MISS_CATEGORIES per event (module doc)."""
    return np.select([np.asarray(detected, bool), np.asarray(peak_score) >= np.asarray(threshold),
                      np.asarray(peak_pct) >= 0.99, np.asarray(peak_pct) >= 0.90],
                     ["detected", *MISS_CATEGORIES[:3]], MISS_CATEGORIES[3])


def event_table(timelines: dict, events: pd.DataFrame, assignment: dict) -> pd.DataFrame:
    """One row per evaluable reference event of the assigned folds, at its fold's (config, threshold)."""
    rows = []
    for fold, (cfg, threshold) in assignment.items():
        tl = timelines[cfg.smooth]
        tl = tl.subset(tl.fold == fold)
        m = match(tl, threshold, len(events), cfg.min_duration_s, cfg.merge_gap_s)
        bg = background_scores(tl)
        in_event = tl.evaluable & (tl.event >= 0)
        per_second = pd.DataFrame({"event": tl.event[in_event], "score": tl.score[in_event],
                                   "hot": tl.score[in_event] >= np.quantile(bg, 0.99)})
        stats = per_second.groupby("event").agg(peak_score=("score", "max"), above_p99_frac=("hot", "mean"))
        ids = events.index[(events.fold == fold) & (events.evaluable_s > 0)]
        e = events.loc[ids].copy()
        e["config"], e["threshold"] = cfg.name, threshold
        e["detected"] = m["event_detected"][ids]
        e["latency_s"] = np.where(e.detected, np.maximum(0, m["event_alarm_s"][ids] - e.start_s), np.nan)
        e = e.join(stats)
        e["peak_pct"] = percentile_of(bg, e.peak_score)
        e["threshold_pct"] = percentile_of(bg, [threshold])[0]
        rows.append(e)
    out = pd.concat(rows).rename_axis("event_row").reset_index()
    out["duration_bin"] = duration_bin(out.duration_s)
    out["outcome"] = miss_category(out.detected, out.peak_score, out.threshold, out.peak_pct)
    return out


def patient_table(timelines: dict, events: pd.DataFrame, assignment: dict) -> pd.DataFrame:
    """events.per_patient() per fold, plus each patient's background score level."""
    rows = []
    for fold, (cfg, threshold) in assignment.items():
        tl = timelines[cfg.smooth]
        tl = tl.subset(tl.fold == fold)
        m = match(tl, threshold, len(events), cfg.min_duration_s, cfg.merge_gap_s)
        p = per_patient(tl, events, m, {fold: threshold})
        bg = background_scores(tl)
        mask = tl.evaluable & (tl.event < 0) & ~tl.ambiguous
        level = pd.DataFrame({"subject_id": tl.subject_id[mask], "hot": tl.score[mask] >= np.quantile(bg, 0.99),
                              "pct": percentile_of(bg, tl.score[mask])})
        level = level.groupby("subject_id").agg(hot_background_frac=("hot", "mean"),
                                                median_background_pct=("pct", "median"))
        rows.append(p.merge(level, on="subject_id", how="left"))
    return pd.concat(rows, ignore_index=True)


# ---- summaries --------------------------------------------------------------------

def sensitivity_by_duration(ev: pd.DataFrame) -> pd.DataFrame:
    return (ev.groupby(["model", "operating_point", "duration_bin"], observed=False)
            .agg(n_events=("detected", "size"), n_detected=("detected", "sum"))
            .assign(sensitivity=lambda d: d.n_detected / d.n_events).reset_index())


def missed_categories(ev: pd.DataFrame) -> pd.DataFrame:
    missed = ev[~ev.detected]
    out = (missed.groupby(["model", "operating_point", "outcome"]).size().rename("n_missed")
           .reindex(pd.MultiIndex.from_product([ev.model.unique(), OPERATING_POINTS, MISS_CATEGORIES],
                                               names=["model", "operating_point", "outcome"]), fill_value=0)
           .reset_index())
    out["share_of_missed"] = out.n_missed / out.groupby(["model", "operating_point"]).n_missed.transform("sum")
    return out


def false_alarm_concentration(patients: pd.DataFrame) -> pd.DataFrame:
    """Per model and operating point: how few patients hold most false alarms, and seizure vs other patients."""
    rows = []
    for (model, op), p in patients.groupby(["model", "operating_point"], sort=False):
        fa = np.sort(p.n_false_alarms.to_numpy())[::-1]
        total = fa.sum()
        share = np.cumsum(fa) / total if total else np.zeros(len(fa))
        rows.append({"model": model, "operating_point": op, "n_patients": len(p), "n_false_alarms": int(total),
                     "patients_with_fa": int((fa > 0).sum()),
                     "top5_share": float(share[4]) if len(share) >= 5 else np.nan,
                     "patients_for_50pct": int(np.searchsorted(share, 0.5) + 1) if total else 0,
                     "patients_for_80pct": int(np.searchsorted(share, 0.8) + 1) if total else 0,
                     "fa_in_seizure_patients": int(p[p.n_events > 0].n_false_alarms.sum()),
                     "spearman_hot_background_vs_fa_per_h": p[["hot_background_frac", "fa_per_h"]]
                     .corr(method="spearman").iloc[0, 1]})
    return pd.DataFrame(rows)


def model_agreement(ev: pd.DataFrame) -> pd.DataFrame:
    """Per operating point and duration bin: events detected by 0, 1, 2, ... models."""
    wide = ev.pivot_table(index=["operating_point", "event_row", "duration_bin"], columns="model",
                          values="detected", aggfunc="first", observed=True)
    n = wide.sum(axis=1).astype(int).rename("n_models_detected").reset_index()
    out = n.groupby(["operating_point", "duration_bin", "n_models_detected"], observed=False).size()
    return out.rename("n_events").reset_index()


def postprocessing_steps(timelines: dict, events: pd.DataFrame, points: dict) -> pd.DataFrame:
    """The postprocessed operating point rebuilt step by step at its own per-fold thresholds."""
    post = points["postprocessed"]
    steps = {"baseline": points["baseline"],
             "threshold + smoothing": {f: (PostProcessing(c.smooth), t) for f, (c, t) in post.items()},
             "+ min duration": {f: (PostProcessing(c.smooth, c.min_duration_s), t) for f, (c, t) in post.items()},
             "+ merge (selected)": post}
    return pd.DataFrame([{"step": name, **evaluate_assignment(timelines, events, a)} for name, a in steps.items()])


def postprocessing_events(ev: pd.DataFrame) -> pd.DataFrame:
    """Per model: events detected by both operating points, only one, or neither, and where the new ones are."""
    rows = []
    for model, e in ev.groupby("model", sort=False):
        wide = e.pivot_table(index=["event_row", "subject_id", "duration_s"], columns="operating_point",
                             values="detected", aggfunc="first").reset_index()
        base_patients = set(wide.subject_id[wide.baseline.astype(bool)])
        new = wide[wide.postprocessed.astype(bool) & ~wide.baseline.astype(bool)]
        rows.append({"model": model,
                     "both": int((wide.baseline.astype(bool) & wide.postprocessed.astype(bool)).sum()),
                     "new_with_postprocessing": len(new),
                     "lost_with_postprocessing": int((wide.baseline.astype(bool)
                                                      & ~wide.postprocessed.astype(bool)).sum()),
                     "neither": int((~wide.baseline.astype(bool) & ~wide.postprocessed.astype(bool)).sum()),
                     "new_median_duration_s": float(new.duration_s.median()) if len(new) else np.nan,
                     "new_in_patients_without_baseline_detection": int((~new.subject_id.isin(base_patients)).sum())})
    return pd.DataFrame(rows)


# ---- plots ------------------------------------------------------------------------

def _figure(n_panels, width=4.4, height=4.2):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from modeling.plot_results import GRID, SURFACE, TEXT_MUTED
    fig, axes = plt.subplots(1, n_panels, figsize=(width * n_panels, height), facecolor=SURFACE, squeeze=False)
    for ax in axes[0]:
        ax.set_facecolor(SURFACE)
        ax.grid(True, axis="y", color=GRID, linewidth=0.8, zorder=0)
        ax.tick_params(colors=TEXT_MUTED)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    return plt, fig, axes[0]


def _save(plt, fig, out_path, note):
    from modeling.plot_results import SURFACE, TEXT_MUTED
    fig.text(0.01, 0.01, note, fontsize=7.5, color=TEXT_MUTED)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(out_path, dpi=150, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)


# Ordinal ramp for ordered categories, light (better) to dark (worse); one hue, so it reads as order.
RAMP = ["#c9dcf5", "#8fb8ec", "#4f8fdf", "#2a78d6", "#1a4f94"]


def plot_sensitivity_by_duration(table: pd.DataFrame, models, out_path, fa_target) -> None:
    from modeling.plot_results import TEXT, TEXT_MUTED
    plt, fig, axes = _figure(2)
    x = np.arange(len(DURATION_LABELS))
    width = 0.8 / len(models)
    for ax, op in zip(axes, OPERATING_POINTS):
        t = table[table.operating_point == op]
        for i, model in enumerate(models):
            r = t[t.model == model].set_index("duration_bin").reindex(DURATION_LABELS)
            ax.bar(x + (i - (len(models) - 1) / 2) * width, 100 * r.sensitivity, width * 0.92, color=COLORS[i],
                   label=model, zorder=2)
        counts = t[t.model == models[0]].set_index("duration_bin").reindex(DURATION_LABELS).n_events
        ax.set_xticks(x, [f"{lab}\n(n={int(n)})" for lab, n in zip(DURATION_LABELS, counts)], fontsize=8, color=TEXT)
        ax.set_ylim(0, 100)
        ax.set_title(f"{op}, <= {fa_target:g} FA/h", color=TEXT, loc="left", fontsize=11)
        ax.set_xlabel("Seizure duration (consensus)", color=TEXT)
    axes[0].set_ylabel("Seizure events detected (%)", color=TEXT)
    axes[0].legend(frameon=False, fontsize=9, labelcolor=TEXT, loc="upper left")
    _save(plt, fig, out_path, "Held-out predictions; thresholds (and postprocessing) chosen on the other 4 folds. "
          "n = evaluable reference events in each duration bin.")


def plot_missed_scores(ev: pd.DataFrame, cats: pd.DataFrame, models, out_path, fa_target) -> None:
    from modeling.plot_results import TEXT, TEXT_MUTED
    plt, fig, axes = _figure(2, width=5.2)
    ax = axes[0]
    labels, y = [], 0
    colors = dict(zip(MISS_CATEGORIES, RAMP[1:]))
    for model in models:
        for op in OPERATING_POINTS:
            c = cats[(cats.model == model) & (cats.operating_point == op)].set_index("outcome").reindex(MISS_CATEGORIES)
            left = 0.0
            for cat in MISS_CATEGORIES:
                share = 100 * c.share_of_missed[cat]
                ax.barh(y, share, left=left, color=colors[cat], height=0.7, zorder=2,
                        label=cat if y == 0 else None, edgecolor="#fcfcfb", linewidth=1)
                if share >= 8:
                    ax.text(left + share / 2, y, f"{share:.0f}%", ha="center", va="center", fontsize=7,
                            color="#fcfcfb" if cat in MISS_CATEGORIES[2:] else TEXT)
                left += share
            labels.append(f"{model} {op} (n={int(c.n_missed.sum())})")
            y += 1
    ax.set_yticks(range(len(labels)), labels, fontsize=8, color=TEXT)
    ax.invert_yaxis()
    ax.grid(False, axis="y")
    ax.grid(True, axis="x", color="#e4e3df")
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of missed seizures (%)", color=TEXT)
    ax.set_title("Why seizures are missed", color=TEXT, loc="left", fontsize=11)
    ax.legend(frameon=False, fontsize=7.5, labelcolor=TEXT, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncols=2)

    ax = axes[1]
    for i, model in enumerate(models):
        e = ev[(ev.model == model) & (ev.operating_point == "baseline")]
        for detected, style in [(False, "-"), (True, ":")]:
            p = np.sort(100 * e[e.detected == detected].peak_pct.to_numpy())
            ax.plot(p, np.arange(1, len(p) + 1) / len(p) * 100, style, color=COLORS[i], linewidth=2,
                    label=f"{model} {'detected' if detected else 'missed'}")
    for q in (90, 99):
        ax.axvline(q, color=TEXT_MUTED, linestyle="--", linewidth=1)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.set_xlabel("Peak score inside the seizure (background percentile)", color=TEXT)
    ax.set_ylabel("Seizures at or below (%)", color=TEXT)
    ax.set_title("Peak scores, baseline", color=TEXT, loc="left", fontsize=11)
    ax.legend(frameon=False, fontsize=7, labelcolor=TEXT, loc="upper left")
    _save(plt, fig, out_path, f"<= {fa_target:g} FA/h. Percentiles of the held-out fold's own background seconds "
          "(descriptive). 'Crossed, too short': score reached the threshold but not for the minimum duration.")


def plot_false_alarms_by_patient(patients: pd.DataFrame, models, out_path, fa_target) -> None:
    from modeling.plot_results import TEXT
    plt, fig, axes = _figure(2, width=5.0)
    ax = axes[0]
    for i, model in enumerate(models):
        for op, style in [("baseline", "--"), ("postprocessed", "-")]:
            fa = np.sort(patients[(patients.model == model) & (patients.operating_point == op)]
                         .n_false_alarms.to_numpy())[::-1]
            ax.plot(np.arange(len(fa) + 1), np.r_[0, 100 * np.cumsum(fa) / fa.sum()], style, color=COLORS[i],
                    linewidth=2, label=f"{model} {op}")
    ax.set_xlim(0, 30)
    ax.set_ylim(0, 100)
    ax.grid(True, axis="x", color="#e4e3df")
    ax.set_xlabel("Patients, most false alarms first", color=TEXT)
    ax.set_ylabel("Cumulative share of false alarms (%)", color=TEXT)
    ax.set_title("False alarms concentrate in few patients", color=TEXT, loc="left", fontsize=11)
    ax.legend(frameon=False, fontsize=7.5, labelcolor=TEXT, loc="lower right")

    ax = axes[1]
    for i, model in enumerate(models):
        p = patients[(patients.model == model) & (patients.operating_point == "baseline")]
        for has_seizure, marker in [(True, "o"), (False, "^")]:
            q = p[(p.n_events > 0) == has_seizure]
            ax.scatter(100 * q.hot_background_frac, q.fa_per_h, s=26, marker=marker, color=COLORS[i], alpha=0.8,
                       edgecolors="#fcfcfb", linewidths=0.8, zorder=2,
                       label=f"{model}, {'seizure' if has_seizure else 'no-seizure'} patients")
    ax.set_xscale("symlog", linthresh=0.1)
    ax.set_yscale("symlog", linthresh=0.5)
    ax.grid(True, axis="x", color="#e4e3df")
    ax.set_xlabel("Background seconds above the fold's 99th percentile (%)", color=TEXT)
    ax.set_ylabel("False alarms per hour", color=TEXT)
    ax.set_title("More high background scores, more false alarms (baseline)", color=TEXT, loc="left", fontsize=11)
    ax.legend(frameon=False, fontsize=6.5, labelcolor=TEXT, loc="upper left")
    _save(plt, fig, out_path, f"<= {fa_target:g} FA/h, held-out operating points. A patient at 1% has background "
          "scoring like the top 1% of the fold (descriptive).")


def plot_model_agreement(agree: pd.DataFrame, n_models, out_path, fa_target) -> None:
    from modeling.plot_results import TEXT
    plt, fig, axes = _figure(2)
    colors = RAMP[::-1][:n_models + 1][::-1]       # 0 models darkest
    x = np.arange(len(DURATION_LABELS))
    for ax, op in zip(axes, OPERATING_POINTS):
        a = agree[agree.operating_point == op].pivot(index="duration_bin", columns="n_models_detected",
                                                    values="n_events").reindex(DURATION_LABELS).fillna(0)
        share = 100 * a.div(a.sum(axis=1), axis=0)
        bottom = np.zeros(len(x))
        for k in range(n_models + 1):
            v = share.get(k, pd.Series(0, index=share.index)).to_numpy()
            ax.bar(x, v, 0.7, bottom=bottom, color=colors[n_models - k], zorder=2, edgecolor="#fcfcfb",
                   linewidth=1, label=f"detected by {k}")
            for xi, (b, vi) in enumerate(zip(bottom, v)):
                if vi >= 7:
                    ax.text(xi, b + vi / 2, f"{vi:.0f}%", ha="center", va="center", fontsize=7,
                            color="#fcfcfb" if k <= 1 else TEXT)
            bottom += v
        ax.set_xticks(x, [f"{lab}\n(n={int(n)})" for lab, n in zip(DURATION_LABELS, a.sum(axis=1))], fontsize=8,
                      color=TEXT)
        ax.set_ylim(0, 100)
        ax.set_title(f"{op}, <= {fa_target:g} FA/h", color=TEXT, loc="left", fontsize=11)
        ax.set_xlabel("Seizure duration (consensus)", color=TEXT)
    axes[0].set_ylabel("Share of seizures (%)", color=TEXT)
    axes[1].legend(frameon=False, fontsize=8, labelcolor=TEXT, loc="upper left", bbox_to_anchor=(1.0, 1.0),
                   title=f"of {n_models} models", title_fontsize=8)
    _save(plt, fig, out_path, "Held-out operating points of ConvLSTM, SVC and RF (feature set 2).")


def plot_postprocessing_steps(steps: pd.DataFrame, models, out_path, fa_target) -> None:
    from modeling.plot_results import TEXT
    plt, fig, axes = _figure(3, width=4.0)
    metrics = [("sensitivity", 100, "Seizure events detected (%)"), ("fa_per_h", 1, "False alarms per hour"),
               ("background_flagged_frac", 100, "Non-seizure time flagged (%)")]
    x = np.arange(len(STEPS))
    for ax, (col, scale, label) in zip(axes, metrics):
        for i, model in enumerate(models):
            s = steps[steps.model == model].set_index("step").reindex(STEPS)
            ax.plot(x, scale * s[col], "-o", color=COLORS[i], linewidth=2, markersize=7, markeredgecolor="#fcfcfb",
                    markeredgewidth=1.5, label=model, zorder=2)
        ax.set_xticks(x, ["baseline", "threshold\n+ smoothing", "+ min\nduration", "+ merge\n(selected)"], fontsize=8,
                      color=TEXT)
        ax.set_title(label, color=TEXT, loc="left", fontsize=10)
        ax.set_ylim(bottom=0)
    axes[1].axhline(fa_target, color="#52514e", linestyle="--", linewidth=1)
    axes[0].legend(frameon=False, fontsize=8, labelcolor=TEXT, loc="lower right")
    _save(plt, fig, out_path, "Each step uses the postprocessed operating point's own per-fold thresholds (chosen on "
          "the other folds). Merging cannot change which seizures are detected; minimum duration can only remove "
          "detections.")


# ---- command line -----------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    parser.add_argument("--feature-set", default="set2")
    parser.add_argument("--fa-target", type=float, default=1.0)
    parser.add_argument("--in-dir", type=Path, default=OUT_DIR.parent)
    parser.add_argument("--pp-dir", type=Path, default=OUT_DIR / "postprocess")
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR / "error_analysis")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    annotations, ev_rows, patient_rows, step_rows = {}, [], [], []
    for model in args.models:
        pred = pd.read_parquet(args.in_dir / f"predictions_{model}_{args.feature_set}.parquet")
        annotations.update(load_all_annotations(set(pred.subject_id.unique()) - set(annotations)))
        points = operating_points(args.pp_dir, model, args.feature_set, args.fa_target)
        smoothings = [c.smooth for a in points.values() for c, _ in a.values()]
        timelines, events = timelines_for(pred, annotations, smoothings)
        for op in OPERATING_POINTS:
            ev_rows.append(event_table(timelines, events, points[op]).assign(model=model, operating_point=op))
            patient_rows.append(patient_table(timelines, events, points[op]).assign(model=model, operating_point=op))
        step_rows.append(postprocessing_steps(timelines, events, points).assign(model=model))
        print(f"{model}: done", flush=True)

    ev = pd.concat(ev_rows, ignore_index=True)
    patients = pd.concat(patient_rows, ignore_index=True)
    steps = pd.concat(step_rows, ignore_index=True)
    tables = {"events": ev, "patients": patients, "postprocessing_steps": steps,
              "sensitivity_by_duration": sensitivity_by_duration(ev), "missed_categories": missed_categories(ev),
              "false_alarm_concentration": false_alarm_concentration(patients),
              "model_agreement": model_agreement(ev), "postprocessing_events": postprocessing_events(ev)}
    front = ["model", "operating_point"]
    for name, df in tables.items():
        cols = [c for c in front if c in df] + [c for c in df if c not in front]
        df[cols].to_csv(args.out_dir / f"{name}.csv", index=False)

    models = list(args.models)
    plot_sensitivity_by_duration(tables["sensitivity_by_duration"], models,
                                 args.out_dir / "sensitivity_by_duration.png", args.fa_target)
    plot_missed_scores(ev, tables["missed_categories"], models, args.out_dir / "missed_scores.png", args.fa_target)
    plot_false_alarms_by_patient(patients, models, args.out_dir / "false_alarms_by_patient.png", args.fa_target)
    plot_model_agreement(tables["model_agreement"], len(models), args.out_dir / "model_agreement.png", args.fa_target)
    plot_postprocessing_steps(steps, models, args.out_dir / "postprocessing_steps.png", args.fa_target)

    pd.set_option("display.width", 200)
    sd = tables["sensitivity_by_duration"]
    print("\nSensitivity by duration\n" + sd.pivot_table(index=["operating_point", "model"], columns="duration_bin",
                                                         values="sensitivity", observed=False).round(3).to_string())
    print("\nMissed seizures\n" + tables["missed_categories"].pivot_table(
        index=["operating_point", "model"], columns="outcome", values="share_of_missed").round(3).to_string())
    print("\nFalse alarms\n" + tables["false_alarm_concentration"].round(3).to_string(index=False))
    print("\nModel agreement (events by number of models detecting them)\n" + tables["model_agreement"].pivot_table(
        index="operating_point", columns="n_models_detected", values="n_events", aggfunc="sum").to_string())
    print("\nPostprocessing steps\n" + steps[["model", "step", "sensitivity", "n_detected", "n_detections",
                                              "n_false_alarms", "fa_per_h", "background_flagged_frac",
                                              "latency_median_s"]].round(4).to_string(index=False))
    print("\nPostprocessing events\n" + tables["postprocessing_events"].to_string(index=False))
    print(f"\nsaved {args.out_dir}")


if __name__ == "__main__":
    main()
