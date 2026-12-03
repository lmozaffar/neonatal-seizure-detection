"""Figures for the final evaluation, from results/final_evaluation/ (run modeling.final_evaluation first).

    .venv/bin/python -m modeling.final_figures

No training, no threshold search, no EEG. Figures in results/final_evaluation/figures/:
  froc_<protocol>.png        threshold-sweep curves (DESCRIPTIVE) with the cross-fitted operating points marked
  roc.png                    pooled window-level ROC (majority labels) and per-second ROC (published reference)
  duration_<protocol>.png    sensitivity and timely sensitivity by seizure duration, 95% patient-bootstrap CIs
  patients.png               per-patient sensitivity vs false alarms per hour (T-BD and LGBM-TB, majority, 1 FA/h)
  latency.png                cumulative latency of new alarms (majority, 1 FA/h)
  burden.png                 seizure-burden coverage, annotated vs alarm-availability
  errors.png                 missed-seizure categories (T-B, T-BD, LGBM-TB, 1 FA/h)
  examples/representative_*.png  DETERMINISTIC RANDOM selection (seed 0) per outcome category of T-BD
  examples/explanatory_*.png     DELIBERATELY SELECTED to illustrate specific points; not representative
  examples/index.csv         every example, its kind, selection rule and outcome
  froc_extended_*, tradeoff_*      EXPLORATORY additional operating points (results/final_evaluation/extended)
Each example shows the three experts' annotations, smoothed window scores with the fold threshold, alarm spans with
their availability times, and the model's per-channel scores (no EEG).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from sklearn.metrics import roc_curve  # noqa: E402

from helsinki.preprocessing import BIPOLAR_NAMES  # noqa: E402
from modeling.events import load_all_annotations, smooth_scores  # noqa: E402
from modeling.final_evaluation import CHANNEL_SCORES, MODELS, OUT, predictions, selection  # noqa: E402
from modeling.phase1_froc import protocol_timelines  # noqa: E402
from modeling.protocols import MAJORITY, PUBLISHED  # noqa: E402

FIG = OUT / "figures"
COLORS = {"A0": "#8c8c8c", "C1": "#2a78d6", "T-BD": "#d62728", "T-B": "#eda100", "LGBM-TB": "#1baf7a"}
SEED = 0
N_REPRESENTATIVE = 2
WINDOW_S = 150


def data(kind: str, model: str, protocol: str, target: float) -> pd.DataFrame:
    return pd.read_parquet(OUT / "data" / f"{kind}__{model}__{protocol}__{target:g}.parquet")


def froc():
    overall = pd.read_csv(OUT / "tables" / "overall.csv")
    for prot in ("majority", "published"):
        fig, ax = plt.subplots(figsize=(7, 5))
        for m in MODELS:
            c = data("curve", m, prot, 1.0).sort_values("fa_per_h")
            ax.plot(c.fa_per_h, c.sensitivity, color=COLORS[m], lw=1.5, label=f"{m} sweep (descriptive)")
            pts = overall[(overall.model == m) & (overall.protocol == prot)]
            ax.errorbar(pts.fa_per_h, pts.sensitivity, yerr=[pts.sensitivity - pts.sensitivity_ci_low,
                                                              pts.sensitivity_ci_high - pts.sensitivity],
                        fmt="o", color=COLORS[m], ms=6, capsize=3)
        ax.axvline(0.25, color="k", ls=":", lw=0.8)
        ax.text(0.26, 0.05, "0.25 FA/h: sweep only,\nno cross-fitted selection", fontsize=7)
        ax.set_xscale("log"); ax.set_xlim(0.1, 3); ax.set_ylim(0, 1)
        ax.set_xlabel("False alarms per hour"); ax.set_ylabel("Event sensitivity")
        ax.set_title(f"FROC, {prot} reference. Lines: threshold sweeps (descriptive);\n"
                     f"points: cross-fitted 1 and 0.5 FA/h selections with 95% CIs", fontsize=9)
        ax.legend(fontsize=7, loc="lower right"); ax.grid(alpha=0.3)
        fig.tight_layout(); fig.savefig(FIG / f"froc_{prot}.png", dpi=150); plt.close(fig)


def roc(preds, annotations):
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    for m in MODELS:
        p = preds[m]
        k = p.eligible.astype(bool) & p.label.isin([0, 1])
        f, t, _ = roc_curve(p.label[k], p.score[k])
        axes[0].plot(f, t, color=COLORS[m], label=m)
        tls, _ = protocol_timelines(p, annotations, PUBLISHED, {1})
        tl = tls[1]
        pos = tl.event >= 0
        keep = tl.evaluable & (pos | ~tl.ambiguous)
        f, t, _ = roc_curve(pos[keep], tl.score[keep])
        axes[1].plot(f, t, color=COLORS[m], label=m)
    for ax, title in zip(axes, ("Pooled window ROC (majority labels, raw scores)",
                                "Pooled per-second ROC (published reference, raw causal scores)")):
        ax.plot([0, 1], [0, 1], "k:", lw=0.8); ax.set_title(title, fontsize=9)
        ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate"); ax.legend(fontsize=8); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(FIG / "roc.png", dpi=150); plt.close(fig)


def duration():
    s = pd.read_csv(OUT / "tables" / "strata.csv")
    order = ["<30 s", "30-60 s", "60-120 s", "120-180 s", "180+ s"]
    for prot in ("majority", "published"):
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
        for ax, metric in zip(axes, ("sensitivity", "timely")):
            x = np.arange(len(order))
            for j, m in enumerate(MODELS):
                d = s[(s.model == m) & (s.protocol == prot) & np.isclose(s.fa_target, 1.0) & (s.dimension == "duration_bin")]
                d = d.set_index("level").reindex(order)
                ax.bar(x + (j - 2) * 0.16, d[metric], 0.16, color=COLORS[m], label=m,
                       yerr=[d[metric] - d[f"{metric}_ci_low"], d[f"{metric}_ci_high"] - d[metric]], capsize=2)
            ax.set_xticks(x); ax.set_xticklabels(order); ax.set_ylim(0, 1); ax.grid(axis="y", alpha=0.3)
            ax.set_title(f"{'Standard' if metric == 'sensitivity' else 'Timely'} sensitivity, {prot}, 1 FA/h selections",
                         fontsize=9)
        axes[0].legend(fontsize=8); axes[0].set_ylabel("Sensitivity (95% patient-bootstrap CI)")
        fig.tight_layout(); fig.savefig(FIG / f"duration_{prot}.png", dpi=150); plt.close(fig)


def patients():
    p = pd.read_csv(OUT / "tables" / "patients.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
    for ax, m in zip(axes, ("T-BD", "LGBM-TB")):
        d = p[(p.model == m) & (p.protocol == "majority") & np.isclose(p.fa_target, 1.0)]
        ev = d[d.n_events > 0]
        ax.scatter(ev.fa_per_h, ev.sensitivity, s=10 + 3 * ev.n_events, color=COLORS[m], alpha=0.7)
        for r in ev[(ev.sensitivity < 0.3) | (ev.fa_per_h > 3)].itertuples():
            ax.annotate(int(r.subject_id), (r.fa_per_h, r.sensitivity), fontsize=7)
        ax.set_xlabel("False alarms per hour (patient)"); ax.set_title(f"{m}: patients with seizures (size = seizures)", fontsize=9)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Patient event sensitivity")
    fig.tight_layout(); fig.savefig(FIG / "patients.png", dpi=150); plt.close(fig)


def latency():
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for m in MODELS:
        e = data("events", m, "majority", 1.0)
        x = np.sort(e.latency_s.dropna().to_numpy())
        ax.step(x, np.arange(1, len(x) + 1) / len(e), color=COLORS[m], label=m, where="post")
    for v in (15, 30, 60):
        ax.axvline(v, color="k", ls=":", lw=0.7)
    ax.set_xlim(0, 180); ax.set_ylim(0, 1)
    ax.set_xlabel("Seconds from onset to a new alarm (alarm availability time, no look-ahead shift)")
    ax.set_ylabel("Share of all seizures"); ax.set_title("Latency of new alarms, majority, 1 FA/h selections", fontsize=9)
    ax.legend(fontsize=8); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(FIG / "latency.png", dpi=150); plt.close(fig)


def burden():
    o = pd.read_csv(OUT / "tables" / "overall.csv")
    o = o[np.isclose(o.fa_target, 1.0)]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, prot in zip(axes, ("majority", "published")):
        d = o[o.protocol == prot].set_index("model").reindex(MODELS)
        x = np.arange(len(MODELS))
        for j, (col, lab) in enumerate((("seizure_burden_annotated", "annotated coverage"),
                                        ("seizure_burden_available", "after alarm availability"))):
            lo = d[col] - d[f"burden_{col.split('_')[-1]}_ci_low"]
            hi = d[f"burden_{col.split('_')[-1]}_ci_high"] - d[col]
            ax.bar(x + (j - 0.5) * 0.38, d[col], 0.38, yerr=[lo, hi], capsize=3, label=lab,
                   color=[COLORS[m] for m in MODELS], alpha=1.0 if j == 0 else 0.5)
        ax.set_xticks(x); ax.set_xticklabels(MODELS); ax.set_ylim(0, 1); ax.grid(axis="y", alpha=0.3)
        ax.set_title(f"Seizure-burden sensitivity, {prot}, 1 FA/h", fontsize=9)
    axes[0].set_ylabel("Share of reference seizure seconds"); axes[0].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(FIG / "burden.png", dpi=150); plt.close(fig)


def errors():
    e = pd.read_csv(OUT / "tables" / "missed_categories.csv")
    e = e[e.dimension == "all"]
    cats = sorted(e.category.unique())
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    for ax, prot in zip(axes, ("majority", "published")):
        d = e[e.protocol == prot].pivot_table(index="model", columns="category", values="n", aggfunc="sum").reindex(
            ["T-B", "T-BD", "LGBM-TB"]).fillna(0)
        bottom = np.zeros(len(d))
        for c in cats:
            ax.bar(d.index, d.get(c, 0), bottom=bottom, label=c)
            bottom += d.get(c, 0).to_numpy()
        ax.set_title(f"Missed seizures by category, {prot}, 1 FA/h (descriptive)", fontsize=9)
    axes[0].set_ylabel("Missed seizures"); axes[1].legend(fontsize=7, loc="upper right")
    fig.tight_layout(); fig.savefig(FIG / "errors.png", dpi=150); plt.close(fig)


def runs_of(idx):
    """(starts, ends) of consecutive integers in idx."""
    if len(idx) == 0:
        return np.array([]), np.array([])
    brk = np.flatnonzero(np.diff(idx) > 1)
    return np.r_[idx[0], idx[brk + 1]], np.r_[idx[brk] + 1, idx[-1] + 1]


def example(preds, annotations, ax_rows, subject, center_s, models, title, chan_model="T-BD"):
    lo, hi = int(center_s) - WINDOW_S, int(center_s) + WINDOW_S
    ann = annotations[subject]
    ax = ax_rows[0]
    for k, name in enumerate("ABC"):
        a = ann[k, max(lo, 0):min(hi, ann.shape[1])]
        ax.fill_between(np.arange(max(lo, 0), max(lo, 0) + len(a)), k, k + np.nan_to_num(a) * 0.8, step="post", color="k")
    ax.set_yticks([0.4, 1.4, 2.4]); ax.set_yticklabels(["expert A", "expert B", "expert C"], fontsize=7)
    ax.set_title(title, fontsize=9); ax.set_xlim(lo, hi)
    ax = ax_rows[1]
    votes = (np.nan_to_num(ann) == 1).sum(0)
    ref = np.flatnonzero(votes[max(lo, 0):min(hi, ann.shape[1])] >= 2) + max(lo, 0)
    for a0, b0 in zip(*runs_of(ref)):
        ax.axvspan(a0, b0, color="0.85", zorder=0, label="majority reference seizure" if a0 == runs_of(ref)[0][0] else None)
    for m in models:
        assign = selection(m, MAJORITY, 1.0)
        p = preds[m]
        fold = int(p[p.subject_id == subject].fold.iloc[0])
        cfg, thr = assign[fold]
        sm = smooth_scores(p, cfg.smooth).sort_index()
        w = sm[(sm.subject_id == subject) & sm.eligible.astype(bool) & (sm.end_s > lo) & (sm.start_s < hi)]
        ax.step(w.end_s, w.score, where="post", color=COLORS[m], lw=1.2, label=f"{m} ({cfg.name})")
        ax.axhline(thr, color=COLORS[m], ls="--", lw=0.8)
        al = data("alarms", m, "majority", 1.0)
        al = al[(al.subject_id == subject) & (al.end_s > lo) & (al.start_s < hi)]
        for r in al.itertuples():
            ax.axvspan(r.start_s, r.end_s, color=COLORS[m], alpha=0.12)
            ax.axvline(r.alarm_s, color=COLORS[m], lw=1.5)
    ax.set_xlim(lo, hi); ax.legend(fontsize=6, loc="upper right")
    ax.set_ylabel("score (dashed: threshold;\nline: alarm available)", fontsize=7)
    ax = ax_rows[2]
    if chan_model in CHANNEL_SCORES:
        ch = np.load(OUT.parent / CHANNEL_SCORES[chan_model])
        p = preds[chan_model]
        rows = np.flatnonzero((p.subject_id.to_numpy() == subject) & (p.end_s.to_numpy() > lo) & (p.start_s.to_numpy() < hi))
        if len(rows):
            ax.imshow(ch[rows].T, aspect="auto", origin="lower", cmap="magma",
                      extent=[p.start_s.iloc[rows[0]] + 6, p.end_s.iloc[rows[-1]], 0, ch.shape[1]])
        ax.set_yticks(np.arange(len(BIPOLAR_NAMES)) + 0.5); ax.set_yticklabels(BIPOLAR_NAMES, fontsize=5)
        ax.set_xlim(lo, hi); ax.set_ylabel(f"{chan_model} channel scores", fontsize=7)
    ax.set_xlabel("seconds in recording")


def examples(preds, annotations):
    out = FIG / "examples"
    out.mkdir(parents=True, exist_ok=True)
    ev = {m: data("events", m, "majority", 1.0).set_index("event_row") for m in MODELS}
    t = ev["T-BD"]
    rng = np.random.default_rng(SEED)
    short = t.duration_s < 60
    al = data("alarms", "T-BD", "majority", 1.0)
    fa = al[al.false_protocol]
    index = []
    rep = {"detected short": t[t.detected & short], "detected long": t[t.detected & ~short],
           "missed short": t[~t.detected & short], "missed long": t[~t.detected & ~short]}
    picks = []
    for name, d in rep.items():
        if len(d):
            for r in rng.choice(d.index.to_numpy(), size=min(N_REPRESENTATIVE, len(d)), replace=False):
                picks.append(("representative", name, int(d.loc[r].subject_id), float(d.loc[r].start_s), ["T-BD"],
                              f"random (seed {SEED}) among T-BD {name} seizures", int(r)))
    for i in rng.choice(len(fa), size=min(N_REPRESENTATIVE, len(fa)), replace=False):
        r = fa.iloc[i]
        picks.append(("representative", "false alarm", int(r.subject_id), float(r.start_s), ["T-BD"],
                      f"random (seed {SEED}) among T-BD false alarms", -1))
    # explanatory (deliberately selected; first in a fixed order so the choice is reproducible)
    def first(mask, how):
        d = t[mask]
        return None if d.empty else d.sort_values(how).iloc[0]
    expl = [
        ("A0 to C1 improvement", (~ev["A0"].detected) & ev["C1"].detected, "duration_s", ["A0", "C1"]),
        ("C1 to T-BD improvement (short)", (~ev["C1"].detected) & t.detected & short, "duration_s", ["C1", "T-BD"]),
        ("short seizure, timely T-BD detection", t.timely & short, "duration_s", ["T-BD"]),
        ("long seizure missed by T-BD", (~t.detected) & ~short, "duration_s", ["T-BD", "LGBM-TB"]),
        ("late detection (confirmed after the seizure ended)", t.late_only, "duration_s", ["T-BD"]),
        ("missed by all five models",
         pd.Series(np.logical_and.reduce([~ev[m].detected.reindex(t.index).fillna(False).astype(bool) for m in MODELS]),
                   index=t.index), "duration_s", list(MODELS)),
    ]
    for name, mask, how, models in expl:
        r = first(mask.reindex(t.index).fillna(False).astype(bool), how)
        if r is not None:
            picks.append(("explanatory", name, int(r.subject_id), float(r.start_s), models,
                          "DELIBERATELY SELECTED (shortest qualifying seizure) to illustrate; not representative", int(r.name)))
    top = fa.sort_values("peak", ascending=False).iloc[0]
    picks.append(("explanatory", "highest-scoring T-BD false alarm", int(top.subject_id), float(top.start_s), ["T-BD", "LGBM-TB"],
                  "DELIBERATELY SELECTED (highest peak score) to illustrate; not representative", -1))
    for k, (kind, name, sid, start, models, rule, row) in enumerate(picks):
        fig, axes = plt.subplots(3, 1, figsize=(10, 6.5), sharex=True, gridspec_kw={"height_ratios": [1, 1.6, 1.6]})
        label = "REPRESENTATIVE (random)" if kind == "representative" else "EXPLANATORY (deliberately selected, not representative)"
        example(preds, annotations, axes, sid, start + 20, models, f"{label}: {name}; patient {sid}, majority reference, 1 FA/h")
        fig.tight_layout()
        fname = f"{kind}_{k:02d}_{name.replace(' ', '_').replace('(', '').replace(')', '').replace(',', '')}.png"
        fig.savefig(out / fname, dpi=130); plt.close(fig)
        e = t.loc[row] if row >= 0 else None
        index.append({"file": fname, "kind": kind, "example": name, "subject_id": sid, "start_s": start,
                      "models": " ".join(models), "selection_rule": rule,
                      "duration_s": None if e is None else int(e.duration_s),
                      "tbd_detected": None if e is None else bool(e.detected),
                      "tbd_timely": None if e is None else bool(e.timely)})
    pd.DataFrame(index).to_csv(out / "index.csv", index=False)


def extended_figures():
    ext = pd.read_csv(OUT / "extended" / "operating_points.csv")
    for prot in ("majority", "published"):
        fig, ax = plt.subplots(figsize=(7.5, 5))
        for m in MODELS:
            c = data("curve", m, prot, 1.0).sort_values("fa_per_h")
            ax.plot(c.fa_per_h, c.sensitivity, color=COLORS[m], lw=1, alpha=0.5)
            d = ext[(ext.model == m) & (ext.protocol == prot)].sort_values("fa_target")
            ax.plot(d.fa_per_h, d.sensitivity, "o-", color=COLORS[m], ms=5, lw=1.5, label=m)
            for r in d.itertuples():
                ax.annotate(f"{r.fa_target:g}", (r.fa_per_h, r.sensitivity), fontsize=6, xytext=(3, -8), textcoords="offset points")
        ax.axvline(2.0, color="k", ls="--", lw=0.8); ax.text(2.02, 0.05, "2 FA/h limit", fontsize=7)
        ax.set_xlim(0, 2.6); ax.set_ylim(0, 1); ax.grid(alpha=0.3)
        ax.set_xlabel("Actual false alarms per hour"); ax.set_ylabel("Event sensitivity")
        ax.set_title(f"EXPLORATORY: cross-fitted selections at 0.25-1.75 FA/h targets (labels), {prot} reference;\n"
                     "faint lines: descriptive sweep of the 1 FA/h selection", fontsize=8)
        ax.legend(fontsize=8, loc="lower right")
        fig.tight_layout(); fig.savefig(FIG / f"froc_extended_{prot}.png", dpi=150); plt.close(fig)
        fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharex=True)
        for ax, (col, lab) in zip(axes.flat, (("sensitivity_short", "Short-seizure (<60 s) sensitivity"),
                                              ("timely", "Timely sensitivity (new alarm before seizure end)"),
                                              ("timely_short", "Timely short-seizure sensitivity"),
                                              ("seizure_burden_available", "Seizure-burden coverage after alarm availability"))):
            for m in MODELS:
                d = ext[(ext.model == m) & (ext.protocol == prot)].sort_values("fa_target")
                ax.plot(d.fa_per_h, d[col], "o-", color=COLORS[m], ms=4, label=m)
            ax.axvline(2.0, color="k", ls="--", lw=0.8); ax.set_title(lab, fontsize=9); ax.set_ylim(0, 1); ax.grid(alpha=0.3)
        for ax in axes[1]:
            ax.set_xlabel("Actual false alarms per hour")
        axes[0, 0].legend(fontsize=8)
        fig.suptitle(f"EXPLORATORY trade-off curves, {prot} reference (points: targets 0.25, 0.5, 1, 1.25, 1.5, 1.75 FA/h)", fontsize=10)
        fig.tight_layout(); fig.savefig(FIG / f"tradeoff_{prot}.png", dpi=150); plt.close(fig)


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    preds = {m: predictions(m) for m in MODELS}
    annotations = load_all_annotations(preds["A0"].subject_id.unique())
    froc(); roc(preds, annotations); duration(); patients(); latency(); burden(); errors()
    examples(preds, annotations)
    if (OUT / "extended" / "operating_points.csv").exists():
        extended_figures()
    print(f"wrote {FIG}")


if __name__ == "__main__":
    main()
