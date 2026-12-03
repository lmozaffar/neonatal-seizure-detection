"""How short seizures are represented in the training labels. Read-only and descriptive.

    .venv/bin/python -m modeling.label_analysis

Uses the annotation CSVs (helsinki.labeling), the reference events of
modeling.events and the window metadata and held-out scores in
results/predictions_<model>_set2.parquet. Needs no EEG, retrains nothing and
changes no existing result.

Current rule (helsinki.labeling, METHODOLOGY.md §7): 12 s windows every 6 s;
label 1 if >= 6 of the window's seconds are consensus seizure (>= 2 of 3
experts), 0 if no expert marks any second, otherwise -1 (ambiguous). Training
windows (modeling.common.training_mask) have label 0/1 and are eligible.

Analyses (outputs in --out-dir, default results/events/label_analysis/)
  event_labels.csv        one row per reference event: the windows overlapping it by
                          label, positive training windows, the share of its seconds
                          covered by positive training windows, its best window's
                          seizure seconds
  duration_summary.csv    the same summarised per duration bin
  training_positives.csv  positive training windows by the duration bin of the event
                          they overlap most, and how much of each is seizure
  missed_vs_labels.csv    for detected vs missed events at the error-analysis
                          operating points: how their windows are labelled
  score_by_seizure_seconds.csv
                          held-out window scores (percentile of the fold's eligible
                          label-0 windows) by the number of consensus seconds in the
                          window: how the models score partly-seizure windows
  score_by_event_duration.csv
                          the same by the duration of the seizure a window belongs to
                          and by how much of it is seizure (1-5 s, 6-11 s, whole window):
                          whole-seizure windows of short vs long seizures separate
                          dilution from the seizure itself
  score_by_time_since_onset.csv
                          whole-seizure windows of seizures >= 60 s by time since onset:
                          whether early seizure activity scores like short seizures do
  convlstm_context.csv    ConvLSTM training targets: how many of their 5 context
                          windows contain seizure, by duration bin
  alternative_labels.csv  what other rules and window grids would give, computed from
                          the annotations alone (no features, so nothing about
                          performance); eligibility of a hypothetical window is
                          approximated as "every second is covered by an eligible
                          12 s window"
  label_coverage.png, score_by_seizure_seconds.png, score_by_event_duration.png,
  alternative_labels.png

Held-out windows of a patient never trained the model that scored them; their
labels describe how that kind of seizure is represented when it is in the
training folds.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from helsinki.labeling import POSITIVE_MIN_S, load_annotations
from helsinki.preprocessing import STRIDE_S, WINDOW_S
from modeling.error_analysis import DURATION_LABELS, duration_bin
from modeling.events import COLORS, OUT_DIR, build_timeline, consensus_seconds

MODELS = ("ConvLSTM", "SVC", "RF")
SEQ_PAST = 5          # modeling.run_convlstm.SEQ_PAST (not imported: that module needs torch)
LABEL_NAMES = {1: "positive", 0: "negative", -1: "ambiguous"}
# (window s, stride s) grids for alternative_labels; the first is the current one.
GRIDS = ((WINDOW_S, STRIDE_S), (8, 4), (6, 3), (4, 2))


def subject_seconds(annotations: np.ndarray, n_seconds: int) -> dict[str, np.ndarray]:
    """annotated, consensus and any_expert per second, padded (not annotated) to n_seconds."""
    padded = np.full((annotations.shape[0], max(n_seconds, annotations.shape[1])), np.nan)
    padded[:, :annotations.shape[1]] = annotations
    annotated, consensus, any_expert = consensus_seconds(padded)
    return {"annotated": annotated, "consensus": consensus, "any_expert": any_expert}


def window_sums(per_second: np.ndarray, start, length) -> np.ndarray:
    """Sum of per_second over [start, start + length) for each start (whole seconds)."""
    c = np.r_[0, np.cumsum(np.asarray(per_second, float))]
    start = np.asarray(start, int)
    return c[np.minimum(start + length, len(per_second))] - c[np.minimum(start, len(per_second))]


def rule_labels(consensus_s, any_expert_s, annotated_s, length, rule: str) -> np.ndarray:
    """1 / 0 / -1 per window under a labelling rule (alternative_labels).

    conservative  >= half the window consensus -> 1; no expert mark -> 0; else -1 (the current rule
                  at 12 s, where half is POSITIVE_MIN_S)
    any_overlap   >= 1 consensus second -> 1; no expert mark -> 0; else -1
    binary50      >= half the window consensus -> 1; else 0 (ambiguous windows become negatives)
    Windows not fully annotated are -1.
    """
    consensus_s, any_expert_s = np.asarray(consensus_s), np.asarray(any_expert_s)
    full = np.asarray(annotated_s) == length
    half = length / 2
    if rule == "conservative":
        out = np.where(consensus_s >= half, 1, np.where(any_expert_s == 0, 0, -1))
    elif rule == "any_overlap":
        out = np.where(consensus_s >= 1, 1, np.where(any_expert_s == 0, 0, -1))
    elif rule == "binary50":
        out = np.where(consensus_s >= half, 1, 0)
    else:
        raise ValueError(f"unknown rule {rule}")
    return np.where(full, out, -1)


def event_window_table(windows: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    """One row per (event, overlapping window): event_row, window row, overlap_s with this event."""
    rows = []
    for sid, ev in events.groupby("subject_id"):
        w = windows[windows.subject_id == sid]
        ws, we = w.start_s.to_numpy(), w.end_s.to_numpy()
        for row, e in ev.iterrows():
            hit = (ws < e.end_s) & (we > e.start_s)
            overlap = np.minimum(we[hit], e.end_s) - np.maximum(ws[hit], e.start_s)
            rows.append(pd.DataFrame({"event_row": row, "window": w.index[hit], "overlap_s": overlap}))
    return pd.concat(rows, ignore_index=True)


def event_labels(windows: pd.DataFrame, events: pd.DataFrame, pairs: pd.DataFrame) -> pd.DataFrame:
    """Per event: overlapping windows by label, positive training windows and seconds covered by them."""
    p = pairs.join(windows[["label", "eligible", "train", "consensus_s", "start_s", "end_s"]], on="window")
    out = events[["subject_id", "fold", "event_id", "start_s", "end_s", "duration_s", "evaluable_s"]].copy()
    g = p.groupby("event_row")
    out["n_windows"] = g.size()
    for value, name in LABEL_NAMES.items():
        out[f"n_{name}"] = p[p.label == value].groupby("event_row").size()
    out["n_ineligible"] = p[~p.eligible].groupby("event_row").size()
    out["n_positive_train"] = p[p.train & (p.label == 1)].groupby("event_row").size()
    out["best_window_overlap_s"] = g.overlap_s.max()
    out = out.fillna({c: 0 for c in out if c.startswith("n_")}).astype({c: int for c in out if c.startswith("n_")})
    covered = []
    for row, e in out.iterrows():
        pos = p[(p.event_row == row) & p.train & (p.label == 1)]
        mask = np.zeros(int(e.duration_s), bool)
        for a, b in zip(pos.start_s, pos.end_s):
            mask[max(0, int(a - e.start_s)):max(0, int(b - e.start_s))] = True
        covered.append(mask.sum())
    out["covered_by_positive_s"] = covered
    out["covered_frac"] = out.covered_by_positive_s / out.duration_s
    out["ambiguous_frac"] = out.n_ambiguous / out.n_windows
    out["duration_bin"] = duration_bin(out.duration_s)
    return out.rename_axis("event_row").reset_index()


def duration_summary(ev: pd.DataFrame) -> pd.DataFrame:
    g = ev.groupby("duration_bin", observed=False)
    return pd.DataFrame({
        "n_events": g.size(),
        "events_with_positive_train": g.apply(lambda d: int((d.n_positive_train > 0).sum()), include_groups=False),
        "events_without_positive_train": g.apply(lambda d: int((d.n_positive_train == 0).sum()), include_groups=False),
        "overlapping_windows": g.n_windows.sum(),
        "ambiguous_windows": g.n_ambiguous.sum(),
        "positive_windows": g.n_positive.sum(),
        "negative_windows": g.n_negative.sum(),
        "ambiguous_share": g.n_ambiguous.sum() / g.n_windows.sum(),
        "median_positive_train_per_event": g.n_positive_train.median(),
        "mean_covered_frac": g.covered_frac.mean(),
        "median_best_window_overlap_s": g.best_window_overlap_s.median(),
    }).reset_index()


def training_positives(windows: pd.DataFrame, pairs: pd.DataFrame, ev: pd.DataFrame) -> pd.DataFrame:
    """Positive training windows by the duration bin of the event they overlap most, vs the bin's share of events."""
    p = pairs.join(windows[["train", "label", "consensus_s"]], on="window")
    p = p[p.train & (p.label == 1)].sort_values("overlap_s").drop_duplicates("window", keep="last")
    p = p.join(ev.set_index("event_row")[["duration_bin"]], on="event_row")
    out = p.groupby("duration_bin", observed=False).agg(
        positive_train_windows=("window", "size"), mean_seizure_seconds=("consensus_s", "mean"),
        share_full_seizure=("consensus_s", lambda s: float((s == WINDOW_S).mean()) if len(s) else np.nan))
    out["share_of_positives"] = out.positive_train_windows / out.positive_train_windows.sum()
    out["share_of_events"] = ev.groupby("duration_bin", observed=False).size() / len(ev)
    return out.reset_index()


def missed_vs_labels(ev: pd.DataFrame, detections: pd.DataFrame, max_duration=30) -> pd.DataFrame:
    """For events shorter than max_duration s: label pattern of detected vs missed events."""
    d = detections.merge(ev, on="event_row", suffixes=("", "_ev"))
    d = d[d.duration_s < max_duration]
    return (d.groupby(["model", "operating_point", "detected"])
            .agg(n_events=("event_row", "size"), median_duration_s=("duration_s", "median"),
                 no_positive_train_share=("n_positive_train", lambda s: float((s == 0).mean())),
                 mean_positive_train=("n_positive_train", "mean"),
                 mean_ambiguous_share=("ambiguous_frac", "mean"),
                 mean_best_window_overlap_s=("best_window_overlap_s", "mean"),
                 mean_covered_frac=("covered_frac", "mean")).reset_index())


def window_percentiles(windows: pd.DataFrame, scores: np.ndarray) -> np.ndarray:
    """Each eligible window's score as the percentile of its fold's eligible label-0 windows (NaN otherwise)."""
    out = np.full(len(windows), np.nan)
    for fold in np.unique(windows.fold):
        rows = (windows.fold == fold).to_numpy() & windows.eligible.to_numpy()
        ref = np.sort(scores[rows & (windows.label == 0).to_numpy()])
        out[rows] = np.searchsorted(ref, scores[rows], side="left") / len(ref)
    return out


def score_by_seizure_seconds(windows: pd.DataFrame, pct: dict[str, np.ndarray]) -> pd.DataFrame:
    rows = []
    for model, p in pct.items():
        w = windows.assign(pct=p)
        w = w[w.eligible & (w.consensus_s > 0)]
        for s, g in w.groupby("consensus_s"):
            rows.append({"model": model, "consensus_s": int(s), "n_windows": len(g),
                         "label": LABEL_NAMES[int(g.label.mode().iloc[0])],
                         "median_pct": g.pct.median(), "q25_pct": g.pct.quantile(0.25), "q75_pct": g.pct.quantile(0.75),
                         "share_above_p99": float((g.pct >= 0.99).mean())})
    return pd.DataFrame(rows)


def score_by_event_duration(windows: pd.DataFrame, pairs: pd.DataFrame, ev: pd.DataFrame,
                            pct: dict[str, np.ndarray]) -> pd.DataFrame:
    """Held-out window scores by the duration bin of the event a window overlaps most and by how
    much of the window is seizure: separates dilution (partial windows) from the seizure itself
    (whole-seizure windows of short vs long events)."""
    main = (pairs.sort_values("overlap_s").drop_duplicates("window", keep="last")
            .join(ev.set_index("event_row")[["duration_bin"]], on="event_row").set_index("window"))
    kind = pd.cut(windows.consensus_s, [0, POSITIVE_MIN_S - 1, WINDOW_S - 1, WINDOW_S],
                  labels=[f"1-{POSITIVE_MIN_S - 1} s", f"{POSITIVE_MIN_S}-{int(WINDOW_S) - 1} s",
                          f"{int(WINDOW_S)} s (whole window)"])
    rows = []
    for model, p in pct.items():
        w = windows.assign(pct=p, kind=kind).join(main[["duration_bin"]])
        w = w[w.eligible & w.duration_bin.notna() & w.kind.notna()]
        for (dbin, k), g in w.groupby(["duration_bin", "kind"], observed=True):
            rows.append({"model": model, "duration_bin": dbin, "seizure_in_window": k, "n_windows": len(g),
                         "median_pct": g.pct.median(), "share_above_p99": float((g.pct >= 0.99).mean())})
    return pd.DataFrame(rows)


def score_by_time_since_onset(windows: pd.DataFrame, pairs: pd.DataFrame, events: pd.DataFrame,
                              pct: dict[str, np.ndarray], min_duration_s=60) -> pd.DataFrame:
    """Whole-seizure windows of seizures lasting >= min_duration_s, by window start minus onset:
    whether early seizure activity scores like short seizures do."""
    main = pairs.sort_values("overlap_s").drop_duplicates("window", keep="last").set_index("window")
    w = windows.join(main[["event_row"]]).join(
        events[["start_s", "duration_s"]].rename(columns={"start_s": "onset_s"}), on="event_row")
    keep = (w.consensus_s == WINDOW_S) & w.eligible & (w.duration_s >= min_duration_s)
    since = pd.cut(w.start_s - w.onset_s, [-np.inf, 12, 30, 60, np.inf], right=False,
                   labels=["0-12 s", "12-30 s", "30-60 s", ">=60 s"])
    rows = []
    for model, p in pct.items():
        g = pd.DataFrame({"since_onset": since[keep], "pct": p[keep.to_numpy()]})
        for b, h in g.groupby("since_onset", observed=True):
            rows.append({"model": model, "window_start_after_onset": b, "n_windows": len(h),
                         "median_pct": h.pct.median(), "share_above_p99": float((h.pct >= 0.99).mean())})
    return pd.DataFrame(rows)


def convlstm_context(windows: pd.DataFrame, pairs: pd.DataFrame, ev: pd.DataFrame) -> pd.DataFrame:
    """Positive ConvLSTM training targets: how many of their SEQ_PAST previous windows contain consensus seizure."""
    w = windows.sort_values(["subject_id", "start_s"])
    has_seizure = (w.consensus_s > 0).astype(int)
    prev = sum(has_seizure.groupby(w.subject_id).shift(k, fill_value=0) for k in range(1, SEQ_PAST + 1))
    w = w.assign(context_with_seizure=prev)
    main = (pairs.sort_values("overlap_s").drop_duplicates("window", keep="last")
            .join(ev.set_index("event_row")[["duration_bin"]], on="event_row").set_index("window"))
    t = w[w.train & (w.label == 1)].join(main[["duration_bin"]])
    return (t.groupby("duration_bin", observed=False)
            .agg(positive_targets=("context_with_seizure", "size"),
                 mean_context_with_seizure=("context_with_seizure", "mean"),
                 share_no_seizure_context=("context_with_seizure", lambda s: float((s == 0).mean()) if len(s) else np.nan),
                 share_full_seizure_context=("context_with_seizure",
                                             lambda s: float((s == SEQ_PAST).mean()) if len(s) else np.nan))
            .reset_index())


def alternative_labels(windows: pd.DataFrame, events: pd.DataFrame, seconds: dict[int, dict]) -> pd.DataFrame:
    """Per grid, rule and duration bin: events with >= 1 positive (approximately eligible) window,
    positive windows per event and their mean seizure share, and window totals per label."""
    rows = []
    for length, stride in GRIDS:
        length, stride = int(length), int(stride)
        per_window, per_event = [], []
        for sid, w in windows.groupby("subject_id"):
            sec = seconds[int(sid)]
            n = int(w.end_s.max())
            gap_free = np.zeros(n, bool)
            for a, b in zip(w.start_s[w.eligible].astype(int), w.end_s[w.eligible].astype(int)):
                gap_free[a:b] = True
            starts = np.arange(0, n - length + 1, stride)
            cons = window_sums(sec["consensus"][:n], starts, length)
            anyx = window_sums(sec["any_expert"][:n], starts, length)
            ann = window_sums(sec["annotated"][:n], starts, length)
            eligible = window_sums(gap_free, starts, length) == length
            labels = {r: rule_labels(cons, anyx, ann, length, r) for r in ("conservative", "any_overlap", "binary50")}
            for rule, lab in labels.items():
                per_window.append(pd.DataFrame({"rule": rule, "label": lab[eligible]}))
                for row, e in events[events.subject_id == sid].iterrows():
                    hit = eligible & (starts < e.end_s) & (starts + length > e.start_s) & (lab == 1)
                    per_event.append({"rule": rule, "event_row": row, "n_positive": int(hit.sum()),
                                      "seizure_share": float(cons[hit].mean() / length) if hit.any() else np.nan})
        pe = pd.DataFrame(per_event).join(events[["duration_s"]], on="event_row")
        pe["duration_bin"] = duration_bin(pe.duration_s)
        pw = pd.concat(per_window).groupby("rule").label.value_counts().unstack(fill_value=0)
        for (rule, dbin), g in pe.groupby(["rule", "duration_bin"], observed=False):
            rows.append({"window_s": length, "stride_s": stride, "rule": rule, "duration_bin": dbin,
                         "n_events": len(g), "events_with_positive": int((g.n_positive > 0).sum()),
                         "median_positive_per_event": float(g.n_positive.median()),
                         "mean_seizure_share_of_positives": float(g.seizure_share.mean()),
                         "windows_positive": int(pw.loc[rule].get(1, 0)), "windows_negative": int(pw.loc[rule].get(0, 0)),
                         "windows_ambiguous": int(pw.loc[rule].get(-1, 0))})
    return pd.DataFrame(rows)


def _axes(n, width=4.6, height=4.2):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from modeling.plot_results import GRID, SURFACE, TEXT_MUTED
    fig, axes = plt.subplots(1, n, figsize=(width * n, height), facecolor=SURFACE, squeeze=False)
    for ax in axes[0]:
        ax.set_facecolor(SURFACE)
        ax.grid(True, axis="y", color=GRID, linewidth=0.8, zorder=0)
        ax.tick_params(colors=TEXT_MUTED)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    return plt, fig, axes[0]


def plot_label_coverage(summary: pd.DataFrame, positives: pd.DataFrame, out_path) -> None:
    from modeling.plot_results import TEXT, TEXT_MUTED, save_with_note
    plt, fig, axes = _axes(3, width=4.2)
    x = np.arange(len(DURATION_LABELS))
    s = summary.set_index("duration_bin").reindex(DURATION_LABELS)
    ticks = [f"{lab}\n(n={int(n)})" for lab, n in zip(DURATION_LABELS, s.n_events)]

    ax = axes[0]
    ax.bar(x, 100 * s.ambiguous_share, 0.7, color=COLORS[0], zorder=2)
    for xi, v in zip(x, 100 * s.ambiguous_share):
        ax.text(xi, v + 1, f"{v:.0f}%", ha="center", fontsize=8, color=TEXT_MUTED)
    ax.set_title("Overlapping windows labelled ambiguous", color=TEXT, loc="left", fontsize=10)
    ax.set_ylabel("Share of windows overlapping the seizure (%)", color=TEXT)

    ax = axes[1]
    ax.bar(x, 100 * s.mean_covered_frac, 0.7, color=COLORS[0], zorder=2)
    for xi, v in zip(x, 100 * s.mean_covered_frac):
        ax.text(xi, v - 6, f"{v:.0f}%", ha="center", fontsize=8, color="#fcfcfb")
    ax.set_title("Seizure seconds inside positive training windows", color=TEXT, loc="left", fontsize=10)
    ax.set_ylabel("Mean share of the seizure (%)", color=TEXT)

    ax = axes[2]
    p = positives.set_index("duration_bin").reindex(DURATION_LABELS)
    ax.bar(x - 0.19, 100 * p.share_of_events, 0.36, color="#c9dcf5", zorder=2, label="share of seizure events")
    ax.bar(x + 0.19, 100 * p.share_of_positives, 0.36, color=COLORS[0], zorder=2, label="share of positive training windows")
    ax.set_title("Who the positive training windows come from", color=TEXT, loc="left", fontsize=10)
    ax.set_ylabel("%", color=TEXT)
    ax.legend(frameon=False, fontsize=8, labelcolor=TEXT, loc="upper left")
    for ax in axes:
        ax.set_xticks(x, ticks, fontsize=7.5, color=TEXT)
        ax.set_ylim(0, 100)
        ax.set_xlabel("Seizure duration (consensus)", color=TEXT)
    save_with_note(fig, out_path, "Current rule: 12 s windows every 6 s, positive if >= 6 consensus seconds, ambiguous "
          "(not trained on) if 1-5 consensus seconds or marks without consensus.")


def plot_score_by_seizure_seconds(table: pd.DataFrame, out_path) -> None:
    from modeling.plot_results import TEXT, TEXT_MUTED, save_with_note
    plt, fig, axes = _axes(1, width=6.6, height=4.4)
    ax = axes[0]
    ax.grid(True, axis="x", color="#e4e3df")
    ax.axvspan(0.5, POSITIVE_MIN_S - 0.5, color="#e4e3df", alpha=0.6, zorder=0)
    ax.text(3, 2, "ambiguous:\nnot trained on", ha="center", fontsize=8, color=TEXT_MUTED)
    for i, model in enumerate(MODELS):
        t = table[table.model == model].sort_values("consensus_s")
        ax.plot(t.consensus_s, 100 * t.median_pct, "-o", color=COLORS[i], linewidth=2, markersize=5, label=model,
                zorder=3)
        ax.fill_between(t.consensus_s, 100 * t.q25_pct, 100 * t.q75_pct, color=COLORS[i], alpha=0.12, zorder=2)
    ax.set_xticks(range(1, int(WINDOW_S) + 1))
    ax.set_xlim(0.5, WINDOW_S + 0.5)
    ax.set_ylim(0, 100)
    ax.set_xlabel("Consensus seizure seconds in the 12 s window", color=TEXT)
    ax.set_ylabel("Held-out score, percentile of negative windows", color=TEXT)
    ax.set_title("Partly-seizure windows score lower", color=TEXT, loc="left", fontsize=11)
    ax.legend(frameon=False, fontsize=9, labelcolor=TEXT, loc="lower right")
    save_with_note(fig, out_path, "Eligible held-out windows; lines: median, bands: 25th-75th percentile. Percentile "
          "of the same fold's eligible label-0 windows (descriptive).")


def plot_score_by_event_duration(table: pd.DataFrame, out_path) -> None:
    from modeling.plot_results import TEXT, save_with_note
    kinds = list(dict.fromkeys(table.seizure_in_window))
    plt, fig, axes = _axes(len(MODELS), width=4.2)
    x = np.arange(len(DURATION_LABELS))
    ramp = ["#c9dcf5", "#4f8fdf", "#1a4f94"]
    for ax, model in zip(axes, MODELS):
        t = table[table.model == model]
        for i, k in enumerate(kinds):
            r = t[t.seizure_in_window == k].set_index("duration_bin").reindex(DURATION_LABELS)
            ax.bar(x + (i - 1) * 0.27, 100 * r.share_above_p99, 0.25, color=ramp[i], zorder=2, label=k)
        ax.set_xticks(x, DURATION_LABELS, fontsize=7.5, color=TEXT)
        ax.set_ylim(0, 60)
        ax.set_title(model, color=TEXT, loc="left", fontsize=11)
        ax.set_xlabel("Duration of the seizure the window belongs to", color=TEXT)
    axes[0].set_ylabel("Windows scoring above the 99th percentile\nof negative windows (%)", color=TEXT)
    axes[0].legend(frameon=False, fontsize=8, labelcolor=TEXT, loc="upper left", title="seizure in window",
                   title_fontsize=8)
    save_with_note(fig, out_path, "Eligible held-out windows overlapping a reference seizure (descriptive). Whole-window "
          "seizure in short seizures vs long ones separates dilution from the seizure itself.")


def plot_alternative_labels(alt: pd.DataFrame, out_path) -> None:
    from modeling.plot_results import TEXT, save_with_note
    rules = ["conservative", "any_overlap"]
    plt, fig, axes = _axes(2, width=5.0)
    x = np.arange(len(DURATION_LABELS))
    ramp = ["#1a4f94", "#2a78d6", "#8fb8ec", "#c9dcf5"]
    for ax, rule in zip(axes, rules):
        for i, (length, stride) in enumerate(GRIDS):
            a = alt[(alt.rule == rule) & (alt.window_s == length)].set_index("duration_bin").reindex(DURATION_LABELS)
            ax.bar(x + (i - 1.5) * 0.2, a.median_positive_per_event, 0.19, color=ramp[i], zorder=2,
                   label=f"{int(length)} s windows, {int(stride)} s stride")
        ax.set_xticks(x, DURATION_LABELS, fontsize=8, color=TEXT)
        ax.set_yscale("log")
        ax.set_ylim(1, 300)
        ax.set_xlabel("Seizure duration (consensus)", color=TEXT)
        ax.set_title(f"{rule.replace('_', '-')} rule", color=TEXT, loc="left", fontsize=11)
    axes[0].set_ylabel("Positive training windows per seizure (median)", color=TEXT)
    axes[0].legend(frameon=False, fontsize=8, labelcolor=TEXT, loc="upper left")
    save_with_note(fig, out_path, "From the annotations alone (no features, so nothing about performance). conservative: "
          ">= half the window consensus; any-overlap: >= 1 consensus second. Eligibility approximated.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--feature-set", default="set2")
    parser.add_argument("--in-dir", type=Path, default=OUT_DIR.parent)
    parser.add_argument("--error-analysis", type=Path, default=OUT_DIR / "error_analysis" / "events.csv")
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR / "label_analysis")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    preds = {m: pd.read_parquet(args.in_dir / f"predictions_{m}_{args.feature_set}.parquet")
             .sort_values(["subject_id", "start_s"]).reset_index(drop=True) for m in MODELS}
    windows = preds[MODELS[0]][["subject_id", "start_s", "end_s", "label", "eligible", "fold"]].copy()
    for m in MODELS[1:]:
        if not preds[m][windows.columns].equals(windows):
            raise ValueError(f"{m}: windows differ from {MODELS[0]}")
    annotations = {int(s): load_annotations(int(s)) for s in windows.subject_id.unique()}
    _, events = build_timeline(preds[MODELS[0]], annotations)

    seconds = {}
    sums = {k: np.zeros(len(windows)) for k in ("consensus", "any_expert", "annotated")}
    for sid, w in windows.groupby("subject_id"):
        seconds[int(sid)] = subject_seconds(annotations[int(sid)], int(w.end_s.max()))
        for k in sums:
            sums[k][w.index] = window_sums(seconds[int(sid)][k], w.start_s, int(WINDOW_S))
    windows["consensus_s"], windows["any_expert_s"] = sums["consensus"].astype(int), sums["any_expert"].astype(int)
    windows["train"] = windows.label.isin([0, 1]) & windows.eligible
    rebuilt = rule_labels(windows.consensus_s, windows.any_expert_s, sums["annotated"], int(WINDOW_S), "conservative")
    if not (rebuilt == windows.label.to_numpy()).all():
        raise ValueError("the conservative rule does not reproduce the saved labels")

    pairs = event_window_table(windows, events)
    ev = event_labels(windows, events, pairs)
    tables = {"event_labels": ev, "duration_summary": duration_summary(ev),
              "training_positives": training_positives(windows, pairs, ev),
              "convlstm_context": convlstm_context(windows, pairs, ev)}
    if args.error_analysis.exists():
        tables["missed_vs_labels"] = missed_vs_labels(ev, pd.read_csv(args.error_analysis)[
            ["model", "operating_point", "event_row", "detected"]])
    pct = {m: window_percentiles(windows, preds[m].score.to_numpy()) for m in MODELS}
    tables["score_by_seizure_seconds"] = score_by_seizure_seconds(windows, pct)
    tables["score_by_event_duration"] = score_by_event_duration(windows, pairs, ev, pct)
    tables["score_by_time_since_onset"] = score_by_time_since_onset(windows, pairs, events, pct)
    tables["alternative_labels"] = alternative_labels(windows, events, seconds)
    for name, df in tables.items():
        df.to_csv(args.out_dir / f"{name}.csv", index=False)

    plot_label_coverage(tables["duration_summary"], tables["training_positives"], args.out_dir / "label_coverage.png")
    plot_score_by_seizure_seconds(tables["score_by_seizure_seconds"], args.out_dir / "score_by_seizure_seconds.png")
    plot_score_by_event_duration(tables["score_by_event_duration"], args.out_dir / "score_by_event_duration.png")
    plot_alternative_labels(tables["alternative_labels"], args.out_dir / "alternative_labels.png")

    pd.set_option("display.width", 220)
    for name in ["duration_summary", "training_positives", "convlstm_context", "missed_vs_labels"]:
        if name in tables:
            print(f"\n{name}\n" + tables[name].round(3).to_string(index=False))
    s = tables["score_by_seizure_seconds"]
    print("\nscore_by_seizure_seconds (median percentile)\n"
          + s.pivot(index="consensus_s", columns="model", values="median_pct").round(3).to_string())
    e = tables["score_by_event_duration"]
    print("\nscore_by_event_duration (share above p99; n windows)\n"
          + e.assign(v=(100 * e.share_above_p99).round(1).astype(str) + "% (" + e.n_windows.astype(str) + ")")
          .pivot_table(index=["model", "seizure_in_window"], columns="duration_bin", values="v", aggfunc="first",
                       observed=True).to_string())
    a = tables["alternative_labels"]
    print("\nalternative_labels: events with >= 1 positive / median positives per event\n"
          + a.assign(v=a.events_with_positive.astype(str) + " / " + a.median_positive_per_event.astype(str))
          .pivot_table(index=["rule", "window_s"], columns="duration_bin", values="v", aggfunc="first",
                       observed=False).to_string())
    o = tables["score_by_time_since_onset"]
    print("\nscore_by_time_since_onset (whole-seizure windows of seizures >= 60 s, share above p99)\n"
          + o.pivot(index="model", columns="window_start_after_onset", values="share_above_p99").round(3).to_string())
    print(f"\nsaved {args.out_dir}")


if __name__ == "__main__":
    main()
