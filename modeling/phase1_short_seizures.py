"""Phase 1: why short seizures are missed. Descriptive: nothing is chosen or tuned here.

    .venv/bin/python -m modeling.phase1_short_seizures                  # ConvLSTM, SVC, RF on set 2
    .venv/bin/python -m modeling.phase1_short_seizures --fa-targets 1

Needs results/phase1/froc/selected.csv (python -m modeling.phase1_froc), the
saved held-out predictions and the annotations. Reuses modeling.events for
matching and modeling.error_analysis for background percentiles and duration bins.

Operating points: for each model, protocol (modeling.protocols) and FA/h target,
the held-out "baseline" (no postprocessing) and "postprocessed" choices of
modeling.phase1_froc, both chosen without the held-out fold.

Each evaluable reference event of a held-out fold, at its fold's (configuration,
threshold), gets exactly one outcome, checked in this order:
  detected                 a detection overlaps it
  removed by min duration  the smoothed score reaches the threshold inside the
                           event, but no run lasts min_duration_s (merging never
                           removes flagged seconds, so it cannot be the cause)
  lost to smoothing        the raw score reaches the threshold inside the event,
                           the smoothed score does not
  high, below threshold    raw peak >= the 90th percentile of the fold's raw
                           background, but below the threshold
  low score                raw peak below that 90th percentile
"High" is split further by peak_pct (>= p99 or p90-p99) in events.csv.
Background = evaluable seconds that are neither reference nor ambiguous, scored
without smoothing; it uses the held-out fold's scores, for description only.

Covariates (majority protocol only, from results/events/label_analysis/
event_labels.csv): best_window_overlap_s (most seizure seconds any 12 s window
holds) and n_positive_train (positive training windows overlapping the event).

Outputs in --out-dir (default results/phase1/short_seizures/):
  events.csv                one row per model, protocol, target, method and event
  categories.csv            outcome counts and shares by duration bin
  postprocessing_losses.csv events detected without postprocessing but not with it,
                            and the reverse, by duration bin, with the outcome
  categories.png            outcomes by duration bin at <= 1 FA/h, majority protocol
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from modeling.common import RESULTS_DIR
from modeling.error_analysis import DURATION_LABELS, background_scores, duration_bin, percentile_of
from modeling.events import DEFAULT_MODELS, OUT_DIR as EVENTS_DIR, load_all_annotations, match
from modeling.phase1_froc import METHODS, OUT_DIR as FROC_DIR, load_assignments, protocol_timelines
from modeling.protocols import PROTOCOLS

OUT_DIR = RESULTS_DIR / "phase1" / "short_seizures"
OUTCOMES = ("detected", "removed by min duration", "lost to smoothing", "high, below threshold", "low score")
SHORT_S = 60


def outcome(detected, smooth_peak, raw_peak, threshold, raw_peak_pct) -> np.ndarray:
    """One of OUTCOMES per event (module doc); NaN peaks (no evaluable second) count as not reaching."""
    with np.errstate(invalid="ignore"):
        conds = [np.asarray(detected, bool), np.asarray(smooth_peak) >= threshold,
                 np.asarray(raw_peak) >= threshold, np.asarray(raw_peak_pct) >= 0.90]
    return np.select(conds, OUTCOMES[:4], OUTCOMES[4])


def _peaks(tl, n_events: int) -> np.ndarray:
    """Maximum score over each event's evaluable seconds (NaN if none)."""
    peak = np.full(n_events, -np.inf)
    sel = tl.evaluable & (tl.event >= 0)
    np.maximum.at(peak, tl.event[sel], tl.score[sel])
    return np.where(np.isfinite(peak), peak, np.nan)


def event_outcomes(timelines: dict, events: pd.DataFrame, assignment: dict) -> pd.DataFrame:
    """One row per evaluable event of the assigned folds with peaks, percentiles and outcome."""
    rows = []
    for fold, (cfg, threshold) in assignment.items():
        raw = timelines[1].subset(timelines[1].fold == fold)
        tl = timelines[cfg.smooth].subset(timelines[cfg.smooth].fold == fold)
        m = match(tl, threshold, len(events), cfg.min_duration_s, cfg.merge_gap_s)
        bg = background_scores(raw)
        ids = events.index[(events.fold == fold) & (events.evaluable_s > 0)]
        e = events.loc[ids].copy()
        e["config"], e["smooth"], e["min_duration_s"], e["merge_gap_s"] = (cfg.name, cfg.smooth, cfg.min_duration_s,
                                                                           cfg.merge_gap_s)
        e["threshold"] = threshold
        e["detected"] = m["event_detected"][ids]
        e["raw_peak"] = _peaks(raw, len(events))[ids]
        e["smooth_peak"] = _peaks(tl, len(events))[ids]
        e["raw_peak_pct"] = percentile_of(bg, e.raw_peak)
        e["threshold_pct"] = percentile_of(bg, [threshold])[0]
        rows.append(e)
    out = pd.concat(rows).rename_axis("event_row").reset_index()
    out["duration_bin"] = duration_bin(out.duration_s)
    out["outcome"] = outcome(out.detected, out.smooth_peak, out.raw_peak, out.threshold, out.raw_peak_pct)
    out["high_band"] = np.where(out.raw_peak_pct >= 0.99, ">= p99", np.where(out.raw_peak_pct >= 0.90, "p90-p99",
                                                                              "< p90"))
    return out


def categories(ev: pd.DataFrame) -> pd.DataFrame:
    keys = ["model", "protocol", "fa_target", "method"]
    idx = pd.MultiIndex.from_product([*(ev[k].unique() for k in keys), DURATION_LABELS + ("< 60 s", "all"), OUTCOMES],
                                     names=keys + ["duration_bin", "outcome"])
    parts = [ev.assign(duration_bin=ev.duration_bin.astype(str)),
             ev[ev.duration_s < SHORT_S].assign(duration_bin="< 60 s"), ev.assign(duration_bin="all")]
    out = (pd.concat(parts).groupby(keys + ["duration_bin", "outcome"]).size().rename("n_events")
           .reindex(idx, fill_value=0).reset_index())
    total = out.groupby(keys + ["duration_bin"]).n_events.transform("sum")
    out["share_of_events"] = out.n_events / total.where(total > 0)
    missed = out.n_events.where(out.outcome != "detected", 0)
    out["share_of_missed"] = missed / missed.groupby([out[k] for k in keys + ["duration_bin"]]).transform("sum")
    out.loc[out.outcome == "detected", "share_of_missed"] = np.nan
    return out[out.groupby(keys + ["duration_bin"]).n_events.transform("sum") > 0]


def postprocessing_losses(ev: pd.DataFrame) -> pd.DataFrame:
    """Per model, protocol, target and duration bin: events gained or lost by postprocessing."""
    keys = ["model", "protocol", "fa_target"]
    base = ev[ev.method == "baseline"].set_index(keys + ["event_row"])
    post = ev[ev.method == "postprocessed"].set_index(keys + ["event_row"])
    w = pd.DataFrame({"duration_bin": base.duration_bin.astype(str), "base": base.detected.astype(bool),
                      "post": post.detected.reindex(base.index).astype(bool),
                      "post_outcome": post.outcome.reindex(base.index)}).reset_index()
    rows = []
    for k, g in w.groupby(keys + ["duration_bin"], sort=False):
        lost = g[g.base & ~g.post]
        rows.append({**dict(zip(keys + ["duration_bin"], k)), "n_events": len(g),
                     "detected_baseline": int(g.base.sum()), "detected_postprocessed": int(g.post.sum()),
                     "lost_with_postprocessing": len(lost), "gained_with_postprocessing": int((~g.base & g.post).sum()),
                     **{f"lost_{o}": int((lost.post_outcome == o).sum()) for o in OUTCOMES[1:]}})
    return pd.DataFrame(rows)


def add_label_covariates(ev: pd.DataFrame, event_labels: Path) -> pd.DataFrame:
    if not event_labels.exists():
        return ev
    lab = pd.read_csv(event_labels, usecols=["subject_id", "event_id", "best_window_overlap_s", "n_positive_train"])
    maj = ev.protocol == "majority"
    merged = ev[maj].merge(lab, on=["subject_id", "event_id"], how="left")
    return pd.concat([merged, ev[~maj]], ignore_index=True)


def plot_categories(cats: pd.DataFrame, models, out_path: Path, protocol="majority", fa_target=1.0) -> None:
    from modeling.error_analysis import RAMP, _figure, _save
    from modeling.plot_results import SURFACE, TEXT, TEXT_MUTED

    plt, fig, axes = _figure(len(models), width=4.6)
    colors = {"detected": "#1baf7a", **dict(zip(OUTCOMES[1:], RAMP[1:]))}
    bins = list(DURATION_LABELS)
    for ax, model in zip(axes, models):
        c = cats[(cats.model == model) & (cats.protocol == protocol) & np.isclose(cats.fa_target, fa_target)
                 & (cats.method == "postprocessed") & cats.duration_bin.isin(bins)]
        bottom = np.zeros(len(bins))
        for o in OUTCOMES:
            share = c[c.outcome == o].set_index("duration_bin").share_of_events.reindex(bins).fillna(0).to_numpy()
            ax.bar(range(len(bins)), 100 * share, bottom=100 * bottom, color=colors[o], label=o, width=0.75,
                   edgecolor=SURFACE, linewidth=1, zorder=2)
            bottom += share
        n = c.groupby("duration_bin").n_events.sum().reindex(bins).fillna(0).astype(int)
        ax.set_xticks(range(len(bins)), [f"{b}\nn={k}" for b, k in zip(bins, n)], fontsize=8, color=TEXT_MUTED)
        ax.set_ylim(0, 100)
        ax.set_title(model, color=TEXT, loc="left", fontsize=11)
    axes[0].set_ylabel("Share of events (%)", color=TEXT)
    axes[-1].legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), frameon=False, fontsize=8, labelcolor=TEXT)
    _save(plt, fig, out_path, f"Postprocessed operating point chosen on other folds for <= {fa_target:g} FA/h, "
          f"{protocol} protocol, held-out events by seizure duration.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    parser.add_argument("--feature-set", default="set2")
    parser.add_argument("--protocols", nargs="+", default=list(PROTOCOLS), choices=list(PROTOCOLS))
    parser.add_argument("--fa-targets", type=float, nargs="+", default=[1.0, 0.5])
    parser.add_argument("--in-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--froc-dir", type=Path, default=FROC_DIR)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    annotations, rows = {}, []
    for model in args.models:
        pred = pd.read_parquet(args.in_dir / f"predictions_{model}_{args.feature_set}.parquet")
        annotations.update(load_all_annotations(set(pred.subject_id.unique()) - set(annotations)))
        for name in args.protocols:
            points = {t: load_assignments(args.froc_dir, model, args.feature_set, name, t) for t in args.fa_targets}
            smoothings = {1} | {c.smooth for p in points.values() for a in p.values() for c, _ in a.values()}
            timelines, events = protocol_timelines(pred, annotations, PROTOCOLS[name], smoothings)
            for target, p in points.items():
                for method in METHODS:
                    rows.append(event_outcomes(timelines, events, p[method])
                                .assign(model=model, feature_set=args.feature_set, protocol=name,
                                        fa_target=target, method=method))
            print(f"{model} {name}: {len(events)} events", flush=True)

    front = ["model", "feature_set", "protocol", "fa_target", "method"]
    ev = add_label_covariates(pd.concat(rows, ignore_index=True), EVENTS_DIR / "label_analysis" / "event_labels.csv")
    ev = ev[front + [c for c in ev if c not in front]]
    cats, losses = categories(ev), postprocessing_losses(ev)
    ev.to_csv(args.out_dir / "events.csv", index=False)
    cats.to_csv(args.out_dir / "categories.csv", index=False)
    losses.to_csv(args.out_dir / "postprocessing_losses.csv", index=False)
    plot_categories(cats, args.models, args.out_dir / "categories.png")

    show = cats[(cats.duration_bin == "< 60 s") & np.isclose(cats.fa_target, 1.0)]
    print("\n" + show.pivot_table(index=["model", "protocol", "method"], columns="outcome", values="n_events",
                                  aggfunc="sum")[list(OUTCOMES)].to_string())
    print(f"\nsaved {args.out_dir}")


if __name__ == "__main__":
    main()
