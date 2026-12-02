"""Phase 1: event-level evaluation under three reference protocols, and FROC curves.

    .venv/bin/python -m modeling.phase1_froc                          # ConvLSTM, SVC, RF on set 2
    .venv/bin/python -m modeling.phase1_froc --models SVC --protocols majority published

Reads results/predictions_<model>_<set>.parquet and the annotation CSVs. Retrains
nothing, needs no EEG and writes only to --out-dir (default results/phase1/froc/).

Protocols (modeling.protocols): majority (ours, 2 of 3 experts), unanimous (all 3,
our rules) and published (all 3, events >= 10 s, false alarms against any expert,
hours without expert disagreement). For each model and protocol:
  * the postprocessing grid of modeling.events (smoothing x minimum duration x
    merge gap) is swept over thresholds per fold;
  * per held-out fold, the threshold (baseline: no postprocessing) or the
    configuration and threshold (postprocessed) are chosen on the other 4 folds
    with modeling.events.lofo_choice, using the protocol's own FA/h; configurations
    are ranked exactly as in modeling.events.postprocess_experiment (other-fold
    sensitivity, then lower other-fold FA/h, then the simpler configuration);
  * nothing about the held-out fold is used for any choice.
For unanimous and published, the choices made under majority are also scored
("majority choice"): the same detections, only the reference changes.

This repeats the selection loop of modeling.events.postprocess_experiment around
modeling.protocols.build_protocol_timeline instead of editing modeling.events.
Under majority the held-out results must equal results/events/postprocess/
comparison.csv; the run checks this and writes reproduction_check.csv.

Outputs in --out-dir:
  protocol_counts.csv     per protocol: events, patients with events, hours and their definitions
  operating_points.csv    held-out results per model, protocol, choice, method and FA/h target
  selected.csv            configuration and threshold chosen for each held-out fold
  curves.csv              all-patient threshold sweeps (descriptive; summed held-out counts)
                          of the baseline and of the configuration chosen most often
  fold_curves.parquet     counts per model, protocol, configuration, threshold and fold
  reproduction_check.csv  majority results vs the committed baseline
  froc_<protocol>.png     sensitivity vs FA/h, with the held-out operating points
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from modeling.common import RESULTS_DIR
from modeling.events import (BASELINE, COLORS, DEFAULT_MODELS, FA_TARGETS, MIN_DURATIONS_S, MERGE_GAPS_S,
                             OUT_DIR as EVENTS_DIR, SMOOTHING, PostProcessing, event_latencies, events_present,
                             load_all_annotations, lofo_choice, match, postprocess_fold_curves, postprocess_grid,
                             smooth_scores)
from modeling.protocols import (PROTOCOLS, Protocol, as_scan_counts, build_protocol_timeline, hours_agreed_by_fold,
                                protocol_fold_counts, protocol_metrics)

OUT_DIR = RESULTS_DIR / "phase1" / "froc"
KEYS = ["smooth", "min_duration_s", "merge_gap_s"]
METHODS = ("baseline", "postprocessed")


# ---- timelines and counts ---------------------------------------------------------

def protocol_timelines(predictions: pd.DataFrame, annotations, protocol: Protocol, smoothings) -> tuple[dict, pd.DataFrame]:
    """{smooth: Timeline} and the protocol's reference events (identical for every smoothing)."""
    timelines = {}
    for k in sorted(set(smoothings)):
        timelines[k], events = build_protocol_timeline(smooth_scores(predictions, k), annotations, protocol)
    return timelines, events


def protocol_fold_curves(timelines: dict, events: pd.DataFrame, configs) -> pd.DataFrame:
    """modeling.events.postprocess_fold_curves() plus hours_agreed per fold."""
    fc = postprocess_fold_curves(timelines, events, configs)
    hours = hours_agreed_by_fold(next(iter(timelines.values())))
    return fc.merge(hours.reset_index(), on="fold", how="left")


def evaluate_protocol_assignment(timelines: dict, events: pd.DataFrame, assignment: dict, protocol: Protocol) -> dict:
    """Held-out metrics (modeling.protocols.protocol_metrics) when fold f uses assignment[f] = (config, threshold)."""
    counts, latencies = [], []
    for fold, (cfg, threshold) in assignment.items():
        tl = timelines[cfg.smooth]
        tl = tl.subset(tl.fold == fold)
        m = match(tl, threshold, len(events), cfg.min_duration_s, cfg.merge_gap_s)
        counts.append(protocol_fold_counts(tl, events, m))
        latencies.append(event_latencies(events, m, events_present(tl, len(events))))
    latency = np.concatenate(latencies)
    return {**protocol_metrics(pd.concat(counts), protocol),
            "latency_median_s": float(np.median(latency)) if len(latency) else np.nan}


# ---- choices ----------------------------------------------------------------------

def _rows_of(fold_curves: pd.DataFrame, cfg: PostProcessing) -> pd.DataFrame:
    return fold_curves[(fold_curves[KEYS] == [cfg.smooth, cfg.min_duration_s, cfg.merge_gap_s]).all(axis=1)]


def choose(fold_curves: pd.DataFrame, configs, protocol: Protocol, fa_target: float):
    """Per held-out fold, chosen on the other folds under the protocol's FA/h:
    ({"baseline": {fold: (config, threshold)}, "postprocessed": {...}}, selected rows)."""
    scan = as_scan_counts(fold_curves, protocol)
    choices = {cfg: lofo_choice(_rows_of(scan, cfg), fa_target) for cfg in configs}
    folds = list(choices[configs[0]].index)
    post, rows = {}, []
    for fold in folds:
        ranked = sorted(configs, key=lambda c: (-choices[c].other_sensitivity[fold], choices[c].other_fa_per_h[fold], c))
        post[fold] = (ranked[0], float(choices[ranked[0]].threshold[fold]))
    assignments = {"baseline": {f: (BASELINE, float(choices[BASELINE].threshold[f])) for f in folds},
                   "postprocessed": post}
    for method, a in assignments.items():
        for fold, (cfg, threshold) in a.items():
            rows.append({"fa_target": fa_target, "method": method, "fold": fold, "config": cfg.name,
                         **dict(zip(KEYS, [cfg.smooth, cfg.min_duration_s, cfg.merge_gap_s])),
                         "threshold": threshold, "other_sensitivity": float(choices[cfg].other_sensitivity[fold]),
                         "other_fa_per_h": float(choices[cfg].other_fa_per_h[fold])})
    return assignments, rows


def load_assignments(froc_dir: Path, model: str, feature_set: str, protocol: str, fa_target: float) -> dict:
    """{"baseline": {fold: (config, threshold)}, "postprocessed": {...}} from selected.csv (own-protocol choices)."""
    sel = pd.read_csv(froc_dir / "selected.csv")
    sel = sel[(sel.model == model) & (sel.feature_set == feature_set) & (sel.protocol == protocol)
              & np.isclose(sel.fa_target, fa_target)]
    if sel.empty:
        raise SystemExit(f"no choices for {model} {feature_set} {protocol} at {fa_target} FA/h in {froc_dir}; "
                         "run `python -m modeling.phase1_froc` first")
    return {method: {int(r.fold): (PostProcessing(int(r.smooth), int(r.min_duration_s), int(r.merge_gap_s)),
                                   float(r.threshold)) for r in s.itertuples()}
            for method, s in sel.groupby("method")}


# ---- curves -----------------------------------------------------------------------

def all_patient_curve(fold_curves: pd.DataFrame, cfg: PostProcessing, protocol: Protocol) -> pd.DataFrame:
    """Summed per-fold counts per threshold as protocol metrics (descriptive, nothing chosen)."""
    rows = [{"threshold": t, **protocol_metrics(g, protocol)} for t, g in _rows_of(fold_curves, cfg).groupby("threshold")]
    return pd.DataFrame(rows).assign(config=cfg.name, **dict(zip(KEYS, [cfg.smooth, cfg.min_duration_s,
                                                                         cfg.merge_gap_s])))


def most_chosen(assignment: dict) -> PostProcessing:
    """The configuration chosen for most folds (ties: the simpler one)."""
    counts = Counter(cfg for cfg, _ in assignment.values())
    return sorted(counts, key=lambda c: (-counts[c], c))[0]


def protocol_counts(timelines: dict, events: pd.DataFrame, protocol: Protocol) -> dict:
    tl = timelines[min(timelines)]
    evaluable = events.evaluable_s > 0
    return {"protocol": protocol.name, "min_votes": protocol.min_votes, "min_event_s": protocol.min_event_s,
            "false_alarm": "overlaps no expert-marked second" if protocol.fa_lenient else "overlaps no reference event",
            "hours_definition": "evaluable, excluding expert disagreement" if protocol.hours_agreed
            else "all evaluable seconds",
            "n_events": int(evaluable.sum()), "n_events_unevaluable": int((~evaluable).sum()),
            "n_patients_with_events": int(events[evaluable].subject_id.nunique()),
            "n_patients": int(np.unique(tl.subject_id).size),
            "hours": tl.evaluable.sum() / 3600, "hours_agreed": (tl.evaluable & ~tl.ambiguous).sum() / 3600,
            "ambiguous_hours": (tl.evaluable & tl.ambiguous).sum() / 3600,
            "n_events_lt60s": int((evaluable & (events.duration_s < 60)).sum())}


# ---- one model --------------------------------------------------------------------

def run_model(pred: pd.DataFrame, annotations, protocols, configs, fa_targets):
    """Results of one model under every protocol, plus majority choices scored under the others."""
    out = {"points": [], "selected": [], "curves": [], "fold_curves": [], "counts": []}
    smoothings = {c.smooth for c in configs}
    majority_choices = {}
    for protocol in protocols:
        timelines, events = protocol_timelines(pred, annotations, protocol, smoothings)
        fc = protocol_fold_curves(timelines, events, configs)
        out["fold_curves"].append(fc.assign(protocol=protocol.name))
        out["counts"].append(protocol_counts(timelines, events, protocol))
        for target in fa_targets:
            assignments, rows = choose(fc, configs, protocol, target)
            out["selected"] += [{**r, "protocol": protocol.name} for r in rows]
            if protocol.name == "majority":
                majority_choices[target] = assignments
            sources = [("own protocol", assignments)]
            if protocol.name != "majority" and target in majority_choices:
                sources.append(("majority choice", majority_choices[target]))
            for choice, a in sources:
                for method in METHODS:
                    out["points"].append({"protocol": protocol.name, "choice": choice, "method": method,
                                          "fa_target": target,
                                          **evaluate_protocol_assignment(timelines, events, a[method], protocol)})
            if target == fa_targets[0]:
                for method, cfg in [("baseline", BASELINE), ("postprocessed", most_chosen(assignments["postprocessed"]))]:
                    out["curves"].append(all_patient_curve(fc, cfg, protocol).assign(protocol=protocol.name,
                                                                                     method=method))
    return out


# ---- reproduction check -----------------------------------------------------------

def reproduction_check(points: pd.DataFrame, committed: Path) -> pd.DataFrame:
    """Majority held-out results vs results/events/postprocess/comparison.csv (same models, targets, methods)."""
    if not committed.exists():
        return pd.DataFrame()
    ref = pd.read_csv(committed)
    mine = points[(points.protocol == "majority") & (points.choice == "own protocol")]
    cols = ["n_events", "n_detected", "n_detections", "n_false_alarms", "n_false_alarms_lenient", "hours",
            "sensitivity", "fa_per_h", "latency_median_s"]
    merged = mine.merge(ref, on=["model", "feature_set", "fa_target", "method"], suffixes=("", "_committed"))
    rows = []
    for r in merged.itertuples():
        diffs = {c: abs(getattr(r, c) - getattr(r, f"{c}_committed")) for c in cols}
        rows.append({"model": r.model, "feature_set": r.feature_set, "fa_target": r.fa_target, "method": r.method,
                     "max_abs_diff": max(diffs.values()), "identical": all(d < 1e-9 for d in diffs.values())})
    return pd.DataFrame(rows)


# ---- plot -------------------------------------------------------------------------

def plot_froc(curves: pd.DataFrame, points: pd.DataFrame, protocol: str, models, out_path: Path) -> None:
    """Per model: sensitivity vs the protocol's FA/h, baseline and most-chosen postprocessing, held-out points."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from modeling.events import _style
    from modeling.plot_results import GRID, SURFACE, TEXT, TEXT_MUTED

    fig, axes = plt.subplots(1, len(models), figsize=(4.8 * len(models), 4.4), facecolor=SURFACE, squeeze=False)
    for ax, model in zip(axes[0], models):
        _style(ax, SURFACE, GRID, TEXT_MUTED)
        for i, method in enumerate(METHODS):
            c = curves[(curves.model == model) & (curves.protocol == protocol) & (curves.method == method)]
            if c.empty:
                continue
            c = c[c.threshold >= c.threshold[c.fa_per_h_protocol.idxmax()]]      # down to the FA/h peak
            c = c[c.fa_per_h_protocol > 0].sort_values("threshold", ascending=False)
            label = "no postprocessing" if method == "baseline" else f"postprocessed ({c.config.iloc[0]})"
            ax.plot(c.fa_per_h_protocol, 100 * c.sensitivity, color=COLORS[i], linewidth=2, label=label, zorder=2)
            for target, fill in [(1.0, COLORS[i]), (0.5, SURFACE)]:
                p = points[(points.model == model) & (points.protocol == protocol) & (points.method == method)
                           & (points.choice == "own protocol") & np.isclose(points.fa_target, target)]
                if len(p):
                    ax.plot(p.fa_per_h_protocol, 100 * p.sensitivity, "o", markersize=8, markerfacecolor=fill,
                            markeredgecolor=COLORS[i], markeredgewidth=2, zorder=3)
        for target in (0.5, 1.0):
            ax.axvline(target, color=TEXT_MUTED, linestyle="--", linewidth=1, zorder=1)
        ax.set_xscale("log")
        ax.set_xlim(0.05, 100)
        ax.set_ylim(0, 100)
        ax.set_title(model, color=TEXT, loc="left", fontsize=11)
        ax.set_xlabel("False alarms per hour (log scale)", color=TEXT)
        ax.legend(loc="upper left", frameon=False, fontsize=8, labelcolor=TEXT)
    axes[0][0].set_ylabel("Seizure events detected (%)", color=TEXT)
    fig.suptitle(f"FROC, {protocol} protocol, set 2, held-out predictions", color=TEXT, x=0.01, ha="left",
                 fontsize=12)
    fig.text(0.01, 0.01, "Lines: summed held-out counts per threshold (descriptive). Dots: held-out operating points, "
             "chosen on the other folds for <= 1 FA/h (filled) and <= 0.5 FA/h (open).", fontsize=7.5,
             color=TEXT_MUTED)
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    fig.savefig(out_path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


# ---- main -------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    parser.add_argument("--feature-set", default="set2")
    parser.add_argument("--protocols", nargs="+", default=list(PROTOCOLS), choices=list(PROTOCOLS))
    parser.add_argument("--in-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--smoothing", type=int, nargs="+", default=list(SMOOTHING))
    parser.add_argument("--min-durations", type=int, nargs="+", default=list(MIN_DURATIONS_S))
    parser.add_argument("--merge-gaps", type=int, nargs="+", default=list(MERGE_GAPS_S))
    parser.add_argument("--fa-targets", type=float, nargs="+", default=list(FA_TARGETS))
    args = parser.parse_args()
    if args.out_dir.resolve() == EVENTS_DIR.resolve() or EVENTS_DIR.resolve() in args.out_dir.resolve().parents:
        raise SystemExit("refusing to write into results/events/ (the committed baseline)")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    configs = postprocess_grid(args.smoothing, args.min_durations, args.merge_gaps)
    if BASELINE not in configs:
        raise SystemExit("the grid must include the baseline (smoothing 1, min duration 0, merge gap 0)")
    # majority first, so its choices can be scored under the other protocols
    protocols = sorted((PROTOCOLS[p] for p in args.protocols), key=lambda p: p.name != "majority")

    annotations, results = {}, {"points": [], "selected": [], "curves": [], "fold_curves": [], "counts": []}
    for model in args.models:
        pred = pd.read_parquet(args.in_dir / f"predictions_{model}_{args.feature_set}.parquet")
        annotations.update(load_all_annotations(set(pred.subject_id.unique()) - set(annotations)))
        print(f"{model} {args.feature_set}: {len(configs)} configurations x {len(protocols)} protocols ...", flush=True)
        out = run_model(pred, annotations, protocols, configs, args.fa_targets)
        key = {"model": model, "feature_set": args.feature_set}
        for name in ["points", "selected"]:
            results[name] += [{**key, **r} for r in out[name]]
        for name in ["curves", "fold_curves"]:
            results[name] += [df.assign(**key) for df in out[name]]
        if not results["counts"]:
            results["counts"] = out["counts"]

    front = ["model", "feature_set"]
    points = pd.DataFrame(results["points"])
    selected = pd.DataFrame(results["selected"])
    curves = pd.concat(results["curves"], ignore_index=True)
    fold_curves = pd.concat(results["fold_curves"], ignore_index=True)
    pd.DataFrame(results["counts"]).to_csv(args.out_dir / "protocol_counts.csv", index=False)
    points.to_csv(args.out_dir / "operating_points.csv", index=False)
    selected[front + ["protocol"] + [c for c in selected if c not in front + ["protocol"]]].to_csv(
        args.out_dir / "selected.csv", index=False)
    curves[front + ["protocol", "method"] + [c for c in curves if c not in front + ["protocol", "method"]]].to_csv(
        args.out_dir / "curves.csv", index=False)
    fold_curves.to_parquet(args.out_dir / "fold_curves.parquet", index=False)
    check = reproduction_check(points, EVENTS_DIR / "postprocess" / "comparison.csv")
    check.to_csv(args.out_dir / "reproduction_check.csv", index=False)
    for protocol in protocols:
        plot_froc(curves, points, protocol.name, args.models, args.out_dir / f"froc_{protocol.name}.png")

    print("\n" + pd.DataFrame(results["counts"])[["protocol", "n_events", "n_patients_with_events", "hours",
                                                   "hours_agreed"]].round(2).to_string(index=False))
    show = ["model", "protocol", "choice", "method", "fa_target", "n_events", "n_detected", "sensitivity",
            "n_false_alarms_protocol", "hours_protocol", "fa_per_h_protocol", "latency_median_s"]
    print("\n" + points[show].round(3).to_string(index=False))
    if len(check):
        print(f"\nreproduces committed majority results: {bool(check.identical.all())} "
              f"(max abs diff {check.max_abs_diff.max():.2e}, {len(check)} rows)")
    print(f"\nsaved {args.out_dir}")


if __name__ == "__main__":
    main()
