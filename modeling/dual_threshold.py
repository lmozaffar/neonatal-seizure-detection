"""Dual-threshold postprocessing: Phase 1 smoothed detections plus high-confidence raw scores.

    .venv/bin/python -m modeling.dual_threshold --check-only      # reference arm vs Phase 1, then stop
    .venv/bin/python -m modeling.dual_threshold                   # SVC, ConvLSTM, RF; majority and published
    .venv/bin/python -m modeling.dual_threshold --models SVC --protocols majority --fa-targets 1

Reads results/predictions_<model>_<set>.parquet, the annotations and the Phase 1
choices in results/phase1/froc/ (selected.csv, operating_points.csv). Retrains
nothing, needs no EEG and writes only to --out-dir (default results/dual_threshold/).

Rule. For held-out fold f, a second is flagged when either path flags it:
  smoothed path  Phase 1's postprocessed choice for f (selected.csv, own protocol, same
                 FA/h target): smoothing k, minimum duration D and threshold t1 >= t1_f.
                 Runs and alarms exactly as modeling.events.match with D.
  raw path       evaluable seconds whose unsmoothed score is >= t2. Runs of consecutive
                 such seconds (a non-evaluable second or a new subject ends a run)
                 shorter than D2 seconds are dropped; a kept run's alarm is the decision
                 time of its D2-th second (its first second when D2 = 0), as for D in
                 modeling.events. With 12 s windows every 6 s, D2 = 0 alarms on one window
                 at or above t2, D2 = 6 needs 6 flagged seconds (one full window; it
                 differs from 0 only where non-evaluable seconds cut a run short), and
                 D2 = 12 needs two consecutive windows (alarm one window later).
The union is matched by modeling.events.match with minimum duration 0 and fold f's
merge gap G, so matching and counting are unchanged.

Alarm times stay causal. Each flagged second gets the time it is known to be flagged:
on the smoothed path the later of its decision time and its run's alarm; on the raw
path its run's alarm (D2 = 0: its own decision time); on both, the earlier of the two.
Every second of a union run then gets the run's earliest known time, which is the
decision time modeling.events.match reads for the run's alarm. With t2 = inf this is
exactly Phase 1's detections and alarms (the reference arm).

Candidates and choice, per held-out fold f (fold f's scores and labels are never used):
  t2: quantiles RAW_QUANTILES (top 1% down to top 0.01%) of the other 4 folds' eligible
      raw window scores, plus inf (no raw path);
  t1: t1_f, plus the modeling.events.QUANTILES levels of the other 4 folds' eligible
      smoothed window scores that are >= t1_f;
  D2: 0, 6, 12 s.
  Every candidate is counted on the other 4 folds with fold f's configuration. Feasible:
  pooled other-fold FA/h (the protocol's own definition) <= the target. Chosen: highest
  other-fold sensitivity; ties: lower other-fold FA/h, higher t2, higher t1, larger D2.
  The reference (t1_f, inf) is feasible by construction. t1_f itself was chosen in
  Phase 1 on a grid pooled across folds (METHODOLOGY.md §21.5); the reference keeps it.

Evaluation (held-out folds). Primary: SVC set 2, majority, <= 1 FA/h, dual vs the
Phase 1 postprocessed reference. Success: pooled FA/h <= 1.00, the paired patient-
bootstrap 95% interval of the change in sensitivity for events < 60 s excludes 0, and
that of the change in overall sensitivity has a lower bound >= -0.02. Paired bootstrap:
N_BOOT resamples of all patients (NumPy seed 0), both arms on the same resample.
Secondary: latency (median, IQR, within 30/60 s, alarms before onset; paired change on
events both arms detect), sensitivity by duration, recovered events by their Phase 1
outcome (modeling.phase1_short_seizures.event_outcomes), false alarms added, per-fold
changes, other targets, protocols and models.

Outputs in --out-dir:
  reproduction_check.csv  reference arm vs results/phase1/froc/operating_points.csv
  candidates.parquet      other-fold counts of every candidate, per held-out fold
  selected.csv            per held-out fold: configuration, t1, t2, D2, other-fold results
  operating_points.csv    held-out results per model, protocol, target and arm
  comparison.csv          paired changes with bootstrap intervals, success flags
  events.csv              one row per held-out event and arm: detected, latency, Phase 1 outcome
  short_seizures.csv      events < 60 s recovered or lost, by Phase 1 outcome
  latency.csv             latency summaries per arm and duration bin
  per_fold.csv            held-out results per fold and arm
  froc_dual.png           Phase 1 curves with both arms' held-out points
"""

from __future__ import annotations

import argparse
import dataclasses
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from modeling.common import RESULTS_DIR
from modeling.error_analysis import DURATION_LABELS, duration_bin
from modeling.events import (COLORS, OUT_DIR as EVENTS_DIR, QUANTILES, PostProcessing, Timeline, load_all_annotations,
                             match, runs, smooth_scores)
from modeling.phase1_froc import OUT_DIR as FROC_DIR, load_assignments, protocol_timelines
from modeling.phase1_short_seizures import event_outcomes
from modeling.protocols import PROTOCOLS, Protocol, protocol_fold_counts, protocol_metrics

OUT_DIR = RESULTS_DIR / "dual_threshold"
PHASE1_DIR = RESULTS_DIR / "phase1"
RAW_QUANTILES = 1 - np.geomspace(1e-2, 1e-4, 20)
D2_VALUES = (0, 6, 12)
SHORT_S = 60
N_BOOT = 2000
SEED = 0
ARMS = ("reference", "dual")
MODELS = ["SVC", "ConvLSTM", "RF"]
PRIMARY = {"model": "SVC", "protocol": "majority", "fa_target": 1.0}


@dataclasses.dataclass(frozen=True)
class DualRule:
    cfg: PostProcessing          # smoothing, minimum duration and merge gap of the smoothed path
    t1: float
    t2: float = np.inf           # inf: no raw path
    d2: int = 0


# ---- detection --------------------------------------------------------------------

def kept_runs(tl: Timeline, flagged: np.ndarray, min_duration_s: int):
    """(start, end, alarm) of the runs of `flagged` lasting >= min_duration_s, as in modeling.events.match."""
    start, end = runs(flagged)
    need = max(min_duration_s, 1)
    keep = end - start >= need
    start, end = start[keep], end[keep]
    return start, end, tl.decision_s[start + need - 1]


def known_times(tl: Timeline, flagged: np.ndarray, min_duration_s: int) -> np.ndarray:
    """Per second: when it is known to be flagged by this path (inf if never)."""
    known = np.full(len(tl.score), np.inf)
    for a, b, alarm in zip(*kept_runs(tl, flagged, min_duration_s)):
        known[a:b] = np.maximum(tl.decision_s[a:b], alarm)
    return known


def smoothed_known(tl_smooth: Timeline, t1: float, cfg: PostProcessing) -> np.ndarray:
    return known_times(tl_smooth, tl_smooth.evaluable & (tl_smooth.score >= t1), cfg.min_duration_s)


def raw_known(tl_raw: Timeline, t2: float, d2: int) -> np.ndarray:
    if not np.isfinite(t2):
        return np.full(len(tl_raw.score), np.inf)
    return known_times(tl_raw, tl_raw.evaluable & (tl_raw.score >= t2), d2)


def combined_timeline(tl_smooth: Timeline, known: np.ndarray) -> Timeline:
    """Timeline whose score is 1 on flagged seconds and whose decision_s is each union run's earliest known time."""
    flagged = np.isfinite(known)
    decision = np.full(len(known), np.inf)
    start, end = runs(flagged)
    if len(start):
        earliest = np.minimum.reduceat(known, start)
        for a, b, t in zip(start, end, earliest):
            decision[a:b] = t
    return dataclasses.replace(tl_smooth, score=flagged.astype(float), decision_s=decision)


def dual_match(tl_smooth: Timeline, tl_raw: Timeline, rule: DualRule, n_events: int,
               cache: dict | None = None) -> dict:
    """modeling.events.match() result of the dual rule (both timelines must cover the same seconds)."""
    def get(key, fn):
        if cache is None:
            return fn()
        if key not in cache:
            cache[key] = fn()
        return cache[key]
    k1 = get(("s", rule.t1), lambda: smoothed_known(tl_smooth, rule.t1, rule.cfg))
    k2 = get(("r", rule.t2, rule.d2), lambda: raw_known(tl_raw, rule.t2, rule.d2))
    tl = combined_timeline(tl_smooth, np.minimum(k1, k2))
    return match(tl, 0.5, n_events, 0, rule.cfg.merge_gap_s)


# ---- candidates and choice --------------------------------------------------------

def candidate_grids(pred_raw: pd.DataFrame, pred_smooth: pd.DataFrame, held_out: int, t1_f: float):
    """(t1 values, t2 values) for held-out fold `held_out`, from the other folds' eligible window scores only."""
    def other(p):
        return p.score[(p.fold != held_out) & p.eligible.astype(bool)].to_numpy(float)
    t2 = np.r_[np.unique(np.quantile(other(pred_raw), RAW_QUANTILES)), np.inf]
    levels = np.unique(np.quantile(other(pred_smooth), QUANTILES))
    t1 = np.unique(np.r_[t1_f, levels[levels >= t1_f]])
    return t1, t2


def candidate_rules(cfg: PostProcessing, t1_values, t2_values) -> list[DualRule]:
    rules = []
    for t1 in t1_values:
        for t2 in t2_values:
            for d2 in (D2_VALUES if np.isfinite(t2) else (0,)):
                rules.append(DualRule(cfg, float(t1), float(t2), d2))
    return rules


def count_candidates(tl_smooth: Timeline, tl_raw: Timeline, events: pd.DataFrame, rules, protocol: Protocol):
    """Pooled counts and protocol metrics of every rule on the given (other-fold) timelines."""
    cache, rows = {}, []
    for r in rules:
        m = dual_match(tl_smooth, tl_raw, r, len(events), cache)
        met = protocol_metrics(protocol_fold_counts(tl_smooth, events, m), protocol)
        rows.append({"t1": r.t1, "t2": r.t2, "d2": r.d2, **met})
    return pd.DataFrame(rows)


def choose_rule(cand: pd.DataFrame, cfg: PostProcessing, fa_target: float) -> tuple[DualRule, pd.Series]:
    """Feasible (other-fold FA/h <= target) rule with the highest other-fold sensitivity; ties in the module doc."""
    feasible = cand[cand.fa_per_h_protocol <= fa_target + 1e-12]
    if feasible.empty:
        raise ValueError("no feasible candidate (the reference should always be feasible)")
    best = feasible.assign(neg_fa=-feasible.fa_per_h_protocol).sort_values(
        ["sensitivity", "neg_fa", "t2", "t1", "d2"], ascending=False).iloc[0]
    return DualRule(cfg, float(best.t1), float(best.t2), int(best.d2)), best


def select_fold(timelines: dict, pred: pd.DataFrame, events, fold: int, cfg: PostProcessing, t1_f: float,
                protocol: Protocol, fa_target: float):
    """(rule, chosen other-fold row, all candidate rows) for held-out `fold`, using the other folds only."""
    tl_s, tl_r = timelines[cfg.smooth], timelines[1]
    other = tl_s.fold != fold
    pred_smooth = smooth_scores(pred, cfg.smooth)
    t1_values, t2_values = candidate_grids(pred, pred_smooth, fold, t1_f)
    cand = count_candidates(tl_s.subset(other), tl_r.subset(other), events,
                            candidate_rules(cfg, t1_values, t2_values), protocol)
    rule, best = choose_rule(cand, cfg, fa_target)
    return rule, best, cand.assign(fold=fold)


# ---- held-out evaluation ----------------------------------------------------------

def held_out(timelines: dict, events: pd.DataFrame, rules: dict, protocol: Protocol):
    """(pooled metrics, per-fold metrics, per-event rows, per-patient rows) when fold f uses rules[f]."""
    counts, ev_rows, pat_rows, fold_rows = [], [], [], []
    for fold, rule in rules.items():
        tl_s = timelines[rule.cfg.smooth].subset(timelines[rule.cfg.smooth].fold == fold)
        tl_r = timelines[1].subset(timelines[1].fold == fold)
        m = dual_match(tl_s, tl_r, rule, len(events))
        c = protocol_fold_counts(tl_s, events, m)
        counts.append(c)
        fold_rows.append({"fold": fold, **protocol_metrics(c, protocol)})
        ids = events.index[(events.fold == fold) & (events.evaluable_s > 0)]
        e = events.loc[ids].copy()
        e["detected"] = m["event_detected"][ids]
        e["latency_signed_s"] = np.where(e.detected, m["event_alarm_s"][ids] - e.start_s, np.nan)
        e["latency_s"] = np.maximum(0, e.latency_signed_s)
        ev_rows.append(e)
        fa = m["det_n_events"] == 0
        det = pd.DataFrame({"subject_id": tl_s.subject_id[m["det_start"]],
                            "fa": (fa & ~m["det_ambiguous"]) if protocol.fa_lenient else fa})
        subjects = np.unique(tl_s.subject_id)
        sec = pd.DataFrame({"subject_id": tl_s.subject_id,
                            "h": tl_s.evaluable & ~tl_s.ambiguous if protocol.hours_agreed else tl_s.evaluable})
        pat_rows.append(pd.DataFrame({"subject_id": subjects, "fold": fold,
                                      "n_false_alarms_protocol": det.groupby("subject_id").fa.sum()
                                      .reindex(subjects, fill_value=0).to_numpy(),
                                      "hours_protocol": sec.groupby("subject_id").h.sum().reindex(subjects)
                                      .to_numpy() / 3600}))
    ev = pd.concat(ev_rows).rename_axis("event_row").reset_index()
    ev["duration_bin"] = duration_bin(ev.duration_s)
    lat = ev.latency_s[ev.detected]
    pooled = {**protocol_metrics(pd.concat(counts), protocol),
              "latency_median_s": float(np.median(lat)) if len(lat) else np.nan}
    return pooled, pd.DataFrame(fold_rows), ev, pd.concat(pat_rows, ignore_index=True)


def patient_table(ev: pd.DataFrame, pat: pd.DataFrame) -> pd.DataFrame:
    """Per patient: events and detections (all, < 60 s), false alarms and hours."""
    short = ev.duration_s < SHORT_S
    g = ev.assign(short=short, det_short=ev.detected & short).groupby("subject_id")
    t = pd.DataFrame({"n_events": g.size(), "n_detected": g.detected.sum(), "n_events_short": g.short.sum(),
                      "n_detected_short": g.det_short.sum()})
    return pat.set_index("subject_id").join(t).fillna(0).reset_index()


def paired_bootstrap(ref_pat: pd.DataFrame, dual_pat: pd.DataFrame, ref_ev: pd.DataFrame, dual_ev: pd.DataFrame,
                     n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    """95% intervals of dual - reference: sensitivity (all, < 60 s), FA/h, median latency on events both detect."""
    subjects = np.sort(ref_pat.subject_id.to_numpy())
    r = ref_pat.set_index("subject_id").loc[subjects]
    d = dual_pat.set_index("subject_id").loc[subjects]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(subjects), size=(n_boot, len(subjects)))

    def ratio(t, num, den):
        return t[num].to_numpy(float)[idx].sum(1) / t[den].to_numpy(float)[idx].sum(1)

    with np.errstate(invalid="ignore", divide="ignore"):
        diffs = {"d_sensitivity": ratio(d, "n_detected", "n_events") - ratio(r, "n_detected", "n_events"),
                 "d_sensitivity_short": ratio(d, "n_detected_short", "n_events_short")
                 - ratio(r, "n_detected_short", "n_events_short"),
                 "d_fa_per_h": ratio(d, "n_false_alarms_protocol", "hours_protocol")
                 - ratio(r, "n_false_alarms_protocol", "hours_protocol")}
    both = ref_ev[["event_row", "subject_id", "detected", "latency_s"]].merge(
        dual_ev[["event_row", "detected", "latency_s"]], on="event_row", suffixes=("_r", "_d"))
    both = both[both.detected_r & both.detected_d]
    pos = both.subject_id.map({s: i for i, s in enumerate(subjects)}).to_numpy()
    delta = both.latency_s_d.to_numpy() - both.latency_s_r.to_numpy()
    by_patient = [delta[pos == i] for i in range(len(subjects))]
    lat = np.full(n_boot, np.nan)
    for b in range(n_boot):
        x = np.concatenate([by_patient[i] for i in idx[b]])
        if len(x):
            lat[b] = np.median(x)
    diffs["d_latency_median_both_s"] = lat
    out = {}
    for k, v in diffs.items():
        lo, hi = np.nanpercentile(v, [2.5, 97.5])
        out[f"{k}_ci_low"], out[f"{k}_ci_high"] = float(lo), float(hi)
    out["d_latency_median_both_s"] = float(np.median(both.latency_s_d - both.latency_s_r)) if len(both) else np.nan
    out["n_detected_both"] = len(both)
    return out


def latency_summary(ev: pd.DataFrame) -> pd.DataFrame:
    rows = []
    det = ev[ev.detected]
    for b, g in [("all", det), *((str(lbl), det[det.duration_bin.astype(str) == lbl]) for lbl in DURATION_LABELS)]:
        x = g.latency_s.to_numpy(float)
        rows.append({"duration_bin": b, "n_detected": len(x),
                     "latency_median_s": np.median(x) if len(x) else np.nan,
                     "latency_q25_s": np.quantile(x, 0.25) if len(x) else np.nan,
                     "latency_q75_s": np.quantile(x, 0.75) if len(x) else np.nan,
                     "within_30s": np.mean(x <= 30) if len(x) else np.nan,
                     "within_60s": np.mean(x <= 60) if len(x) else np.nan,
                     "n_alarm_before_onset": int((g.latency_signed_s < 0).sum())})
    return pd.DataFrame(rows)


# ---- reproduction check -----------------------------------------------------------

CHECK_COLUMNS = ["n_events", "n_detected", "sensitivity", "n_false_alarms_protocol", "hours_protocol",
                 "fa_per_h_protocol", "latency_median_s"]


def reproduction_rows(model, feature_set, protocol, fa_target, pooled: dict, phase1: pd.DataFrame) -> dict:
    ref = phase1[(phase1.model == model) & (phase1.feature_set == feature_set) & (phase1.protocol == protocol)
                 & np.isclose(phase1.fa_target, fa_target) & (phase1.choice == "own protocol")
                 & (phase1.method == "postprocessed")]
    if len(ref) != 1:
        return {"model": model, "protocol": protocol, "fa_target": fa_target, "identical": False,
                "note": f"{len(ref)} Phase 1 rows"}
    ref = ref.iloc[0]
    diffs = {c: abs(float(pooled[c]) - float(ref[c])) for c in CHECK_COLUMNS}
    return {"model": model, "protocol": protocol, "fa_target": fa_target,
            **{f"diff_{c}": v for c, v in diffs.items()},
            "identical": all(v == 0 or v < 1e-12 for v in diffs.values()), "note": ""}


# ---- plot -------------------------------------------------------------------------

def plot_froc(points: pd.DataFrame, curves: pd.DataFrame, models, protocols, out_path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from modeling.events import _style
    from modeling.plot_results import GRID, SURFACE, TEXT, TEXT_MUTED

    fig, axes = plt.subplots(len(protocols), len(models), figsize=(4.6 * len(models), 4.2 * len(protocols)),
                             facecolor=SURFACE, squeeze=False)
    for i, protocol in enumerate(protocols):
        for j, model in enumerate(models):
            ax = axes[i][j]
            _style(ax, SURFACE, GRID, TEXT_MUTED)
            c = curves[(curves.model == model) & (curves.protocol == protocol) & (curves.method == "postprocessed")]
            if len(c):
                c = c[c.threshold >= c.threshold[c.fa_per_h_protocol.idxmax()]]
                c = c[c.fa_per_h_protocol > 0].sort_values("threshold", ascending=False)
                ax.plot(c.fa_per_h_protocol, 100 * c.sensitivity, color=TEXT_MUTED, linewidth=1.5,
                        label="Phase 1 postprocessed (sweep)", zorder=2)
            for k, arm in enumerate(ARMS):
                for target, fill in [(1.0, COLORS[k]), (0.5, SURFACE)]:
                    p = points[(points.model == model) & (points.protocol == protocol) & (points.arm == arm)
                               & np.isclose(points.fa_target, target)]
                    if len(p):
                        ax.plot(p.fa_per_h_protocol, 100 * p.sensitivity, "o", markersize=8, markerfacecolor=fill,
                                markeredgecolor=COLORS[k], markeredgewidth=2, zorder=3,
                                label=f"{arm}, <= {target:g} FA/h")
            for target in (0.5, 1.0):
                ax.axvline(target, color=TEXT_MUTED, linestyle="--", linewidth=1, zorder=1)
            ax.set_xscale("log")
            ax.set_xlim(0.1, 10)
            ax.set_ylim(0, 80)
            ax.set_title(f"{model}, {protocol}", color=TEXT, loc="left", fontsize=11)
            ax.set_xlabel("False alarms per hour (log scale)", color=TEXT)
            if j == 0:
                ax.set_ylabel("Seizure events detected (%)", color=TEXT)
    axes[0][-1].legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), frameon=False, fontsize=8, labelcolor=TEXT)
    fig.text(0.01, 0.01, "Held-out operating points; every threshold chosen on the other folds. Filled: <= 1 FA/h, "
             "open: <= 0.5 FA/h. Grey: Phase 1 postprocessed sweep (descriptive).", fontsize=7.5, color=TEXT_MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(out_path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


# ---- main -------------------------------------------------------------------------

def _refuse(out_dir: Path) -> None:
    for protected in (EVENTS_DIR, PHASE1_DIR):
        p = protected.resolve()
        if out_dir.resolve() == p or p in out_dir.resolve().parents:
            raise SystemExit(f"refusing to write into {protected} (preserved baseline)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", default=MODELS)
    parser.add_argument("--feature-set", default="set2")
    parser.add_argument("--protocols", nargs="+", default=["majority", "published"], choices=list(PROTOCOLS))
    parser.add_argument("--fa-targets", type=float, nargs="+", default=[1.0, 0.5])
    parser.add_argument("--n-boot", type=int, default=N_BOOT)
    parser.add_argument("--in-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--froc-dir", type=Path, default=FROC_DIR)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--check-only", action="store_true", help="run the reference-arm check and stop")
    args = parser.parse_args()
    _refuse(args.out_dir)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    phase1 = pd.read_csv(args.froc_dir / "operating_points.csv")

    # Load everything, build the reference arm and check it before any candidate is counted.
    annotations, setups, checks = {}, [], []
    for model in args.models:
        pred = pd.read_parquet(args.in_dir / f"predictions_{model}_{args.feature_set}.parquet")
        annotations.update(load_all_annotations(set(pred.subject_id.unique()) - set(annotations)))
        for name in args.protocols:
            protocol = PROTOCOLS[name]
            assign = {t: load_assignments(args.froc_dir, model, args.feature_set, name, t)["postprocessed"]
                      for t in args.fa_targets}
            smoothings = {1} | {c.smooth for a in assign.values() for c, _ in a.values()}
            timelines, events = protocol_timelines(pred, annotations, protocol, smoothings)
            for target, a in assign.items():
                ref_rules = {f: DualRule(cfg, t1) for f, (cfg, t1) in a.items()}
                ref = held_out(timelines, events, ref_rules, protocol)
                checks.append(reproduction_rows(model, args.feature_set, name, target, ref[0], phase1))
                setups.append((model, pred, protocol, target, timelines, events, a, ref_rules, ref))
    check = pd.DataFrame(checks)
    check.to_csv(args.out_dir / "reproduction_check.csv", index=False)
    print(check[["model", "protocol", "fa_target", "identical"]].to_string(index=False), flush=True)
    if not check.identical.all():
        print("\nreference arm does NOT reproduce Phase 1; stopping (see reproduction_check.csv)", flush=True)
        sys.exit(1)
    print(f"\nreference arm reproduces Phase 1 exactly ({len(check)} rows)", flush=True)
    if args.check_only:
        return

    selected, candidates, points, comparison, ev_all, short_rows, lat_rows, fold_rows = ([] for _ in range(8))
    for model, pred, protocol, target, timelines, events, a, ref_rules, ref in setups:
        key = {"model": model, "feature_set": args.feature_set, "protocol": protocol.name, "fa_target": target}
        print(f"{model} {protocol.name} <= {target:g} FA/h: selecting ...", flush=True)
        dual_rules = {}
        for fold, (cfg, t1_f) in a.items():
            rule, best, cand = select_fold(timelines, pred, events, fold, cfg, t1_f, protocol, target)
            dual_rules[fold] = rule
            candidates.append(cand.assign(**key))
            raw_tl = timelines[1].subset(timelines[1].fold == fold)
            n_lt6 = 0
            if np.isfinite(rule.t2):
                s, e = runs(raw_tl.evaluable & (raw_tl.score >= rule.t2))
                n_lt6 = int(((e - s) < 6).sum())
            selected.append({**key, "fold": fold, "config": cfg.name, "smooth": cfg.smooth,
                             "min_duration_s": cfg.min_duration_s, "merge_gap_s": cfg.merge_gap_s, "t1_phase1": t1_f,
                             "t1": rule.t1, "t2": rule.t2, "d2": rule.d2, "raw_path": bool(np.isfinite(rule.t2)),
                             "other_sensitivity": best.sensitivity, "other_fa_per_h": best.fa_per_h_protocol,
                             "n_candidates": len(cand), "n_feasible": int((cand.fa_per_h_protocol <= target).sum()),
                             "held_out_raw_runs_lt6s": n_lt6})
        dual = held_out(timelines, events, dual_rules, protocol)
        arms = {"reference": ref, "dual": dual}
        for arm, (pooled, folds, ev, pat) in arms.items():
            short = ev.duration_s < SHORT_S
            points.append({**key, "arm": arm, **pooled,
                           "n_events_short": int(short.sum()), "n_detected_short": int((ev.detected & short).sum()),
                           "sensitivity_short": float((ev.detected & short).sum() / short.sum())})
            fold_rows.append(folds.assign(**key, arm=arm))
            lat_rows.append(latency_summary(ev).assign(**key, arm=arm))
            ev_all.append(ev.assign(**key, arm=arm))
        pats = {arm: patient_table(v[2], v[3]) for arm, v in arms.items()}
        boot = paired_bootstrap(pats["reference"], pats["dual"], ref[2], dual[2], args.n_boot)
        pr, pd_ = points[-2], points[-1]
        row = {**key, "sensitivity_short_reference": pr["sensitivity_short"], "sensitivity_short_dual": pd_["sensitivity_short"],
               "d_sensitivity_short": pd_["sensitivity_short"] - pr["sensitivity_short"],
               "sensitivity_reference": pr["sensitivity"], "sensitivity_dual": pd_["sensitivity"],
               "d_sensitivity": pd_["sensitivity"] - pr["sensitivity"],
               "fa_per_h_reference": pr["fa_per_h_protocol"], "fa_per_h_dual": pd_["fa_per_h_protocol"],
               "d_fa_per_h": pd_["fa_per_h_protocol"] - pr["fa_per_h_protocol"],
               "n_false_alarms_added": pd_["n_false_alarms_protocol"] - pr["n_false_alarms_protocol"],
               "latency_median_reference_s": pr["latency_median_s"], "latency_median_dual_s": pd_["latency_median_s"],
               **boot}
        row["success"] = bool(row["fa_per_h_dual"] <= 1.0 and row["d_sensitivity_short_ci_low"] > 0
                              and row["d_sensitivity_ci_low"] >= -0.02)
        row["primary"] = all(key[k] == v for k, v in PRIMARY.items())
        comparison.append(row)

        # recovered / lost events by their Phase 1 outcome (reference arm = Phase 1 postprocessed)
        outcomes = event_outcomes(timelines, events, a)[["event_row", "outcome"]]
        both = ref[2][["event_row", "duration_s", "detected"]].merge(dual[2][["event_row", "detected"]],
                                                                     on="event_row", suffixes=("_ref", "_dual"))
        both = both.merge(outcomes, on="event_row")
        both["duration_bin"] = duration_bin(both.duration_s).astype(str)
        for scope, g in [("< 60 s", both[both.duration_s < SHORT_S]), ("all", both)]:
            for oc, h in g.groupby("outcome"):
                short_rows.append({**key, "scope": scope, "phase1_outcome": oc, "n_events": len(h),
                                   "recovered": int((~h.detected_ref & h.detected_dual).sum()),
                                   "lost": int((h.detected_ref & ~h.detected_dual).sum())})

    front = ["model", "feature_set", "protocol", "fa_target"]

    def save(rows, name, frame=False):
        df = pd.concat(rows, ignore_index=True) if frame else pd.DataFrame(rows)
        df = df[front + [c for c in df if c not in front]]
        if name.endswith(".parquet"):
            df.to_parquet(args.out_dir / name, index=False)
        else:
            df.to_csv(args.out_dir / name, index=False)
        return df

    save(selected, "selected.csv")
    save(candidates, "candidates.parquet", frame=True)
    pts = save(points, "operating_points.csv")
    comp = save(comparison, "comparison.csv")
    ev_df = save(ev_all, "events.csv", frame=True)
    save(short_rows, "short_seizures.csv")
    save(lat_rows, "latency.csv", frame=True)
    save(fold_rows, "per_fold.csv", frame=True)
    curves_path = args.froc_dir / "curves.csv"
    curves = pd.read_csv(curves_path) if curves_path.exists() else pd.DataFrame(columns=["model", "protocol", "method"])
    plot_froc(pts, curves, args.models, args.protocols, args.out_dir / "froc_dual.png")

    show = ["model", "protocol", "fa_target", "sensitivity_short_reference", "sensitivity_short_dual",
            "d_sensitivity_short_ci_low", "d_sensitivity_short_ci_high", "sensitivity_reference", "sensitivity_dual",
            "d_sensitivity_ci_low", "d_sensitivity_ci_high", "fa_per_h_reference", "fa_per_h_dual",
            "latency_median_reference_s", "latency_median_dual_s", "success", "primary"]
    print("\n" + comp[show].round(3).to_string(index=False))
    print(f"\n{len(ev_df)} event rows; saved {args.out_dir}")


if __name__ == "__main__":
    main()
