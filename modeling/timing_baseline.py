"""Fair timing baseline: existing detector vs a timing-optimised single threshold vs the two-threshold rule.

    .venv/bin/python -m modeling.timing_baseline --n-jobs 2

EXPLORATORY, no retraining. Frozen in FROZEN (committed before the first run). Timeliness is a separate question from
the original sensitivity claim and is reported separately.

Alarm availability. Every alarm time is the moment the alarm can actually be raised: the decision time of the second
that completes it (modeling.events: the end of the earliest-ending 12 s eligible window containing that second), with
smoothing over past windows only (modeling.events.smooth_scores; it never delays or advances a window's decision
time), the minimum duration counted to its D-th second, and, for the two-threshold rule, the first confirming second
(two_threshold below). Not included: the zero-phase preprocessing filters, which can look about 0.75-1.75 s past a
window's end (METHODOLOGY.md section 21.2).

Definitions (one merged alarm = modeling.events grouping with the configuration's merge gap; its alarm time A is the
alarm of its first run; its credit seconds are its seconds >= T_high, i.e. all its seconds for a single threshold)
  standard detection     some alarm has a credit second inside the seizure (any time); for single thresholds this
                         is exactly the existing protocol; for the two-threshold rule it excludes low-threshold-only
                         credit
  new alarm              an alarm with A >= seizure onset (an alarm with A < onset is "ongoing" across onset)
  timely detection       a new alarm with credit seconds inside the seizure and onset <= A <= seizure end (end_s)
  within X s             a new alarm with credit seconds inside the seizure and onset <= A <= onset + X, X = 15, 30, 60
  latency                A - onset of the earliest new crediting alarm (detected seizures with a new alarm)
  pre-onset (ongoing)    share of standard-detected seizures with a crediting alarm whose A < onset
  false alarm            an alarm with no credit second in any reference event (published: in any expert-marked
                         second); consolidation-free count: each false alarm split wherever its credit seconds are more
                         than the merge gap apart (two_threshold pieces)
  alarm burden           seconds under alarm (first to last second of each merged alarm) per hour; also for false
                         alarms only
Selection (identical procedure, objective and grids for every method; outer held-out labels never used)
  configurations: modeling.events.postprocess_grid() (64: smoothing x minimum duration x merge gap); thresholds: the
  pooled quantile grid of each smoothing (modeling.events.QUANTILES), scanned from the strictest down; offsets of the
  low threshold: single threshold {0}, two-threshold {0, 2, 4, 6, 8, 12} (the frozen set of E22, not
  widened). Per held-out fold f, on the other four folds: per (configuration, offset) modeling.events.scan_down on
  consolidation-free FA/h <= target; then the highest other-fold timely sensitivity (ties: lower FA/h, simpler
  configuration, smaller offset). Existing baseline: the saved own-protocol selections, scored the same way.
Frozen primary: T-B two-threshold minus T-B timing-optimised single threshold, majority, 1 FA/h selections, matched
consolidation-free FA/h at the lower realised rate, timely sensitivity: >= +2 points, 95% lower bound > 0; short timely
lower bound >= -2 points; realised consolidation-free FA/h <= 1.10; robustness as modeling.tb_vs_tbd.
Limitations: patient-cross-fitted, not strictly nested (other-fold scores come from models trained with fold f); the
threshold grid pools every fold's scores; T-B and T-BD were themselves chosen on these patients.

Outputs in results/timing_baseline/: frozen_criteria.json, selected.csv, metrics.csv, comparison.csv, matched_fa.csv,
per_fold.csv, influence.csv, duration_bins.csv, verdict.json, summary.md
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from modeling import short_fusion as sf
from modeling.common import RESULTS_DIR
from modeling.events import FA_TARGETS, QUANTILES, Timeline, load_all_annotations, postprocess_grid, runs
from modeling.phase1_froc import protocol_timelines
from modeling.protocols import MAJORITY, PUBLISHED, Protocol
from modeling.tb_vs_tbd import compare_arms, md_table, predictions, selection, verdict, write_frozen
from modeling.temporal_c1 import MATCH_STEPS

OUT_DIR = RESULTS_DIR / "timing_baseline"
LABEL = "EXPLORATORY: no retraining; patient-cross-fitted, not strictly nested; timeliness reported separately"
MODELS = ("T-B", "T-BD")
PROTOCOL_LIST = (MAJORITY, PUBLISHED)
WITHIN_S = (15, 30, 60)
SHORT_S = 60
LOW_OFFSETS = (0, 2, 4, 6, 8, 12)
METHODS = {"existing": None, "single-timing": (0,), "two-threshold": LOW_OFFSETS}
FROZEN = {
    "definitions": "see module docstring (timely: new alarm, onset <= A <= end_s, credit seconds inside the seizure)",
    "selection": {"configs": "postprocess_grid (64)", "thresholds": "QUANTILES grid per smoothing",
                  "offsets": {"single-timing": [0], "two-threshold": list(LOW_OFFSETS)},
                  "objective": "other-fold timely sensitivity at other-fold consolidation-free FA/h <= target"},
    "primary": {"comparison": "T-B two-threshold minus T-B single-timing", "protocol": "majority", "fa_target": 1.0,
                "fa_point": "lowest_realised", "metric": "timely sensitivity", "min_d_sensitivity": 0.02,
                "d_sensitivity_ci_low_above": 0.0, "min_d_sensitivity_short_ci_low": -0.02, "max_realised_fa_per_h": 1.10},
    "robustness": {"exclusions_point_estimate_above": 0.0, "exclusions": ["without 16", "without 41", "without 16 and 41"],
                   "min_folds_ahead": 3, "max_top_patient_share": 0.40},
    "secondary": ["single-timing minus existing (timeliness from re-tuning alone)", "standard sensitivity (separate)",
                  "within 15/30/60 s", "latency on seizures both detect", "pre-onset alarms", "alarm burden",
                  "T-BD", "published reference", "0.5 FA/h"],
}


def two_threshold(tl: Timeline, t_low: float, t_high: float, n_events: int, min_duration_s: int, merge_gap_s: int) -> dict:
    """Runs >= t_low lasting the minimum duration and confirmed by a second >= t_high, merged with the merge gap, in
    modeling.events.match's layout; t_low = t_high is the existing detector. Also returns each merged alarm's
    consolidation-free count: the number of pieces its confirming seconds split into at gaps above the merge gap."""
    t_low = min(t_low, t_high)
    start, end = runs(tl.evaluable & (tl.score >= t_low))
    need = max(min_duration_s, 1)
    keep = end - start >= need
    start, end = start[keep], end[keep]
    high = tl.evaluable & (tl.score >= t_high)
    cum = np.r_[0, np.cumsum(high)]
    confirmed = cum[end] - cum[start] > 0
    start, end = start[confirmed], end[confirmed]
    # alarm time: the later of the D-th second and the first confirming second
    nxt = np.full(len(high) + 1, len(high))
    hi_idx = np.flatnonzero(high)
    nxt[hi_idx] = hi_idx
    nxt = np.minimum.accumulate(nxt[::-1])[::-1]
    alarm = np.maximum(tl.decision_s[start + need - 1], tl.decision_s[nxt[start]]) if len(start) else np.array([])

    new = np.r_[True, (start[1:] - end[:-1] > merge_gap_s) | (tl.subject_id[start[1:]] != tl.subject_id[start[:-1]])][:len(start)]
    group = np.cumsum(new) - 1
    first = np.flatnonzero(new)
    last = np.r_[first[1:], len(start)][:len(first)] - 1
    delta = np.zeros(len(tl.score) + 1, np.int64)
    delta[start] += 1
    delta[end] -= 1
    on = np.cumsum(delta)[:-1] > 0
    marker = np.zeros(len(on), np.int64)
    marker[start] = 1
    run_of = np.cumsum(marker) - 1
    n = max(n_events, 1)
    n_groups = len(first)
    det_alarm = alarm[first] if n_groups else np.array([])

    idx = np.flatnonzero(on & (tl.event >= 0))
    key = np.unique(group[run_of[idx]] * n + tl.event[idx])
    g_of, e_of = key // n, key % n
    amb = np.flatnonzero(on & tl.ambiguous)
    ev_alarm = np.full(n_events, np.inf)
    np.minimum.at(ev_alarm, e_of, det_alarm[g_of])

    hs, he = runs(on & high)
    if len(hs):
        g_h = group[run_of[hs]]
        new_h = np.r_[True, (g_h[1:] != g_h[:-1]) | (hs[1:] - he[:-1] > merge_gap_s)]
        pieces = np.bincount(g_h[new_h], minlength=n_groups)
    else:
        pieces = np.zeros(n_groups, int)
    return {"det_start": start[first] if n_groups else start, "det_end": end[last] if n_groups else end,
            "det_alarm_s": det_alarm, "det_n_events": np.bincount(g_of, minlength=n_groups),
            "det_ambiguous": np.bincount(group[run_of[amb]], minlength=n_groups) > 0,
            "event_detected": np.isfinite(ev_alarm), "event_alarm_s": ev_alarm, "on": on, "pieces": pieces}


def alarms(tl: Timeline, events: pd.DataFrame, t_low: float, t_high: float, cfg, protocol: Protocol) -> dict:
    ex = two_threshold(tl, t_low, t_high, len(events), cfg.min_duration_s, cfg.merge_gap_s)
    det_start, det_end, A = ex["det_start"], ex["det_end"], ex["det_alarm_s"]
    n_g, n_e = len(det_start), len(events)
    conf = ex["on"] & tl.evaluable & (tl.score >= min(t_high, np.inf))
    idx = np.flatnonzero(conf)
    g_of = np.searchsorted(det_start, idx, side="right") - 1
    in_ev = tl.event[idx] >= 0
    key = np.unique(g_of[in_ev] * max(n_e, 1) + tl.event[idx][in_ev])
    pg, pe = key // max(n_e, 1), key % max(n_e, 1)
    onset, end = events.start_s.to_numpy(), events.end_s.to_numpy()
    a = A[pg] if len(pg) else np.array([])
    new = a >= onset[pe]
    out = {"standard": np.zeros(n_e, bool), "timely": np.zeros(n_e, bool), "ongoing": np.zeros(n_e, bool),
           "latency": np.full(n_e, np.inf), **{f"within_{x}": np.zeros(n_e, bool) for x in WITHIN_S}}
    out["standard"][pe] = True
    out["ongoing"][pe[~new]] = True
    out["timely"][pe[new & (a <= end[pe])]] = True
    for x in WITHIN_S:
        out[f"within_{x}"][pe[new & (a <= onset[pe] + x)]] = True
    np.minimum.at(out["latency"], pe[new], a[new] - onset[pe[new]])
    # false alarms on credit seconds (protocol rule), consolidation-free pieces, burden
    n_ev_g = np.bincount(pg, minlength=n_g)
    amb_g = np.bincount(g_of[tl.ambiguous[idx]], minlength=n_g) > 0
    fa = n_ev_g == 0
    if protocol.fa_lenient:
        fa = fa & ~amb_g
    pieces = np.maximum(ex["pieces"], 1)
    span = (det_end - det_start).astype(float)
    out.update(det_start=det_start, det_n_events=n_ev_g, det_ambiguous=amb_g, fa=fa, pieces=pieces, span=span)
    return out


def match_layout(o: dict, detected: str, consolidation_free: bool = True) -> dict:
    """modeling.events.match()-style dict for modeling.short_fusion.patient_counts."""
    rep = np.where(o["fa"], o["pieces"], 1) if consolidation_free else np.ones(len(o["det_start"]), int)
    return {"event_detected": o[detected], "det_start": np.repeat(o["det_start"], rep),
            "det_n_events": np.repeat(o["det_n_events"], rep), "det_ambiguous": np.repeat(o["det_ambiguous"], rep)}


def fold_counts(tl: Timeline, events: pd.DataFrame, o: dict, protocol: Protocol) -> dict:
    present = np.zeros(len(events), bool)
    present[tl.event[tl.event >= 0]] = True
    ok = present & (events.evaluable_s.to_numpy() > 0)
    ef = events.fold.to_numpy()
    short = events.duration_s.to_numpy() < SHORT_S
    gf = tl.fold[o["det_start"]] if len(o["det_start"]) else np.array([], int)
    keep = tl.evaluable & ~tl.ambiguous if protocol.hours_agreed else tl.evaluable
    b = lambda mask, w=None: np.bincount(ef[mask] if w is None else gf[mask], weights=w, minlength=5)[:5]
    return {"n_events": b(ok), "n_short": b(ok & short), "standard": b(ok & o["standard"]), "timely": b(ok & o["timely"]),
            "timely_short": b(ok & o["timely"] & short),
            "fa_cf": np.bincount(gf[o["fa"]], weights=o["pieces"][o["fa"]], minlength=5)[:5] if len(gf) else np.zeros(5),
            "hours": np.bincount(tl.fold[keep], minlength=5)[:5] / 3600}


def scan_config(pred, annotations, protocol, cfg, offsets, targets=FA_TARGETS) -> pd.DataFrame:
    """Per-fold counts of every (threshold index, offset) for one configuration, scanning down until every fold's
    other-fold consolidation-free FA/h exceeds the largest target (no lofo scan can continue past that point)."""
    tls, events = protocol_timelines(pred, annotations, protocol, {cfg.smooth})
    tl = tls[cfg.smooth]
    grid = np.unique(np.quantile(tl.score[tl.evaluable], QUANTILES))
    rows = []
    for o in offsets:
        for i in range(len(grid) - 1, -1, -1):
            c = fold_counts(tl, events, alarms(tl, events, grid[max(i - o, 0)], grid[i], cfg, protocol), protocol)
            rows += [{"smooth": cfg.smooth, "min_duration_s": cfg.min_duration_s, "merge_gap_s": cfg.merge_gap_s,
                      "offset": o, "i": i, "fold": f, **{k: float(v[f]) for k, v in c.items()}} for f in range(5)]
            fa_tot, h_tot = c["fa_cf"].sum(), c["hours"].sum()
            other = (fa_tot - c["fa_cf"]) / (h_tot - c["hours"])
            if (other > max(targets)).all():
                break
    return pd.DataFrame(rows)


def choose(cands: pd.DataFrame, fold: int, target: float, offsets) -> pd.Series:
    keys = ["smooth", "min_duration_s", "merge_gap_s", "offset", "i"]
    other = cands[(cands.fold != fold) & cands.offset.isin(offsets)].groupby(keys)[
        ["n_events", "timely", "fa_cf", "hours"]].sum().reset_index()
    other["sens"] = other.timely / other.n_events
    other["fa_h"] = other.fa_cf / other.hours
    best = []
    for _, g in other.groupby(keys[:4]):
        g = g.sort_values("i", ascending=False)
        ok = np.cumprod(g.fa_h.to_numpy() <= target + 1e-12).astype(bool)
        if ok.any():
            best.append(g[ok].iloc[-1])
    b = pd.DataFrame(best)
    return b.sort_values(["sens", "fa_h", "smooth", "min_duration_s", "merge_gap_s", "offset"],
                         ascending=[False, True, True, True, True, True]).iloc[0]


def held_out(pred, annotations, protocol, plan: dict, subjects, detected: str) -> dict:
    """plan[fold] = (cfg, grid, i, offset). Tables for modeling.tb_vs_tbd.compare_arms, FA consolidation-free."""
    tls, events = protocol_timelines(pred, annotations, protocol, {cfg.smooth for cfg, *_ in plan.values()})
    ev_rows, pat_rows, extra = [], [], []
    for fold, (cfg, grid, i, o) in plan.items():
        tl = tls[cfg.smooth].subset(tls[cfg.smooth].fold == fold)
        a = alarms(tl, events, grid[max(i - o, 0)], grid[i], cfg, protocol)
        ids = events.index[(events.fold == fold) & (events.evaluable_s > 0)]
        e = events.loc[ids, ["subject_id", "fold", "start_s", "end_s", "duration_s"]].copy()
        e["detected"] = a[detected][ids]
        e["latency_s"] = np.where(np.isfinite(a["latency"][ids]), a["latency"][ids], np.nan)
        for k in ("standard", "timely", "ongoing", *(f"within_{x}" for x in WITHIN_S)):
            e[k] = a[k][ids]
        ev_rows.append(e.rename_axis("event_row").reset_index())
        subj = np.unique(tl.subject_id)
        keep = tl.evaluable & ~tl.ambiguous if protocol.hours_agreed else tl.evaluable
        hours = pd.Series(tl.subject_id[keep]).value_counts().reindex(subj, fill_value=0) / 3600
        sid_g = tl.subject_id[a["det_start"]] if len(a["det_start"]) else np.array([], int)
        fa_cf = pd.Series(a["pieces"][a["fa"]], index=sid_g[a["fa"]]).groupby(level=0).sum().reindex(subj, fill_value=0)
        fa_m = pd.Series(1, index=sid_g[a["fa"]]).groupby(level=0).sum().reindex(subj, fill_value=0)
        burden = pd.Series(a["span"], index=sid_g).groupby(level=0).sum().reindex(subj, fill_value=0)
        fa_burden = pd.Series(a["span"][a["fa"]], index=sid_g[a["fa"]]).groupby(level=0).sum().reindex(subj, fill_value=0)
        pat_rows.append(pd.DataFrame({"subject_id": subj, "fold": fold, "n_false_alarms_protocol": fa_cf.to_numpy(),
                                      "n_false_alarms_merged": fa_m.to_numpy(), "burden_s": burden.to_numpy(),
                                      "fa_burden_s": fa_burden.to_numpy(), "hours_protocol": hours.to_numpy()}))
    ev = pd.concat(ev_rows, ignore_index=True)
    pat = pd.concat(pat_rows, ignore_index=True).sort_values("subject_id")
    short = ev.duration_s < SHORT_S
    g = ev.assign(short=short, ds=ev.detected & short).groupby("subject_id")
    t = pd.DataFrame({"n_events": g.size(), "n_detected": g.detected.sum(), "n_events_short": g.short.sum(),
                      "n_detected_short": g.ds.sum()})
    table = pat.set_index("subject_id")[["n_false_alarms_protocol", "hours_protocol"]].join(t).fillna(0).reset_index()
    table = table.assign(n_events_long=table.n_events - table.n_events_short,
                         n_detected_long=table.n_detected - table.n_detected_short)

    def matches(step):
        for fold, (cfg, grid, i, o) in plan.items():
            tl = tls[cfg.smooth].subset(tls[cfg.smooth].fold == fold)
            j = int(np.clip(i + step, 0, len(grid) - 1))
            yield tl, match_layout(alarms(tl, events, grid[max(j - o, 0)], grid[j], cfg, protocol), detected)
    curve = sf.build_curve(MATCH_STEPS, matches, subjects, protocol, events)
    return {"table": table, "events": ev, "patients": pat, "curve": curve}


def metrics_row(t: dict, key: dict) -> dict:
    e, p = t["events"], t["patients"]
    short = e.duration_s < SHORT_S
    hours = p.hours_protocol.sum()
    both = e[e.standard & np.isfinite(e.latency_s)]
    return {**key, "n_events": len(e), "standard_sensitivity": e.standard.mean(), "timely_sensitivity": e.timely.mean(),
            "new_alarm_during_seizure": e.timely.mean(), "timely_short": e[short].timely.mean(),
            "timely_long": e[~short].timely.mean(), "standard_short": e[short].standard.mean(),
            **{f"within_{x}_s": e[f"within_{x}"].mean() for x in WITHIN_S},
            "pre_onset_share_of_standard": float((e.standard & e.ongoing).sum() / max(e.standard.sum(), 1)),
            "latency_median_s": both.latency_s.median(), "latency_q75_s": both.latency_s.quantile(0.75),
            "fa_per_h_consolidation_free": p.n_false_alarms_protocol.sum() / hours,
            "fa_per_h_merged": p.n_false_alarms_merged.sum() / hours,
            "alarm_burden_s_per_h": p.burden_s.sum() / hours, "fa_burden_s_per_h": p.fa_burden_s.sum() / hours,
            "label": LABEL}


def run(out_dir: Path, n_jobs: int) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    digest = write_frozen(out_dir, FROZEN)
    preds = {m: predictions(m) for m in MODELS}
    annotations = load_all_annotations(preds["T-B"].subject_id.unique())
    subjects = np.sort(preds["T-B"].subject_id.unique())
    configs = postprocess_grid()
    t0 = time.time()
    cand_path = out_dir / "candidates.parquet"
    if cand_path.exists():
        cands = pd.read_parquet(cand_path)
    else:
        jobs = [(m, p, c) for m in MODELS for p in PROTOCOL_LIST for c in configs]
        parts = Parallel(n_jobs=n_jobs, verbose=5)(delayed(scan_config)(preds[m], annotations, p, c, LOW_OFFSETS)
                                                   for m, p, c in jobs)
        cands = pd.concat([d.assign(model=m, protocol=p.name) for (m, p, _), d in zip(jobs, parts)], ignore_index=True)
        cands.to_parquet(cand_path, index=False)
    print(f"candidates: {len(cands)} rows, {(time.time() - t0) / 60:.1f} min", flush=True)

    selected, metrics, res = [], [], {k: [] for k in ("comparison", "matched", "per_fold", "per_patient", "influence",
                                                       "duration")}
    for protocol in PROTOCOL_LIST:
        tls_cache = {}
        for target in FA_TARGETS:
            arms = {}
            for model in MODELS:
                pred = preds[model]
                for method, offs in METHODS.items():
                    plan = {}
                    if method == "existing":
                        for f, (cfg, t) in selection(model, protocol, target).items():
                            if cfg.smooth not in tls_cache.setdefault(model, {}):
                                tls_cache[model][cfg.smooth] = protocol_timelines(pred, annotations, protocol, {cfg.smooth})[0][cfg.smooth]
                            grid = np.unique(np.quantile(tls_cache[model][cfg.smooth].score[tls_cache[model][cfg.smooth].evaluable], QUANTILES))
                            plan[f] = (cfg, grid, int(np.argmin(np.abs(grid - t))), 0)
                    else:
                        c = cands[(cands.model == model) & (cands.protocol == protocol.name)]
                        for f in range(5):
                            s = choose(c, f, target, offs)
                            cfg = next(x for x in configs if (x.smooth, x.min_duration_s, x.merge_gap_s)
                                       == (int(s.smooth), int(s.min_duration_s), int(s.merge_gap_s)))
                            if cfg.smooth not in tls_cache.setdefault(model, {}):
                                tls_cache[model][cfg.smooth] = protocol_timelines(pred, annotations, protocol, {cfg.smooth})[0][cfg.smooth]
                            grid = np.unique(np.quantile(tls_cache[model][cfg.smooth].score[tls_cache[model][cfg.smooth].evaluable], QUANTILES))
                            plan[f] = (cfg, grid, int(s.i), int(s.offset))
                            selected.append({"model": model, "method": method, "protocol": protocol.name,
                                             "fa_target": target, "fold": f, "config": cfg.name, "offset": int(s.offset),
                                             "t_high": float(grid[int(s.i)]), "t_low": float(grid[max(int(s.i) - int(s.offset), 0)]),
                                             "other_timely_sensitivity": float(s.sens), "other_fa_per_h_cf": float(s.fa_h)})
                    name = f"{model} {method}"
                    for detected in ("timely", "standard"):
                        arms[name, detected] = held_out(pred, annotations, protocol, plan, subjects, detected)
                    metrics.append(metrics_row(arms[name, "timely"], {"model": model, "method": method,
                                                                      "protocol": protocol.name, "fa_target": target}))
            for model in MODELS:
                for arm, ref in ((f"{model} two-threshold", f"{model} single-timing"),
                                 (f"{model} single-timing", f"{model} existing"),
                                 (f"{model} two-threshold", f"{model} existing")):
                    for detected in ("timely", "standard"):
                        out = compare_arms(arm, arms[arm, detected], ref, arms[ref, detected], protocol.name, target,
                                           subjects, annotations)
                        for k, v in out.items():
                            res[k] += [{**r, "metric": detected} for r in v]
            print(f"{protocol.name} {target}: done ({(time.time() - t0) / 60:.1f} min)", flush=True)
    pd.DataFrame(selected).to_csv(out_dir / "selected.csv", index=False)
    pd.DataFrame(metrics).to_csv(out_dir / "metrics.csv", index=False)
    names = {"matched": "matched_fa", "duration": "duration_bins"}
    tables = {k: pd.DataFrame(v) for k, v in res.items()}
    for k, df in tables.items():
        df.to_csv(out_dir / f"{names.get(k, k)}.csv", index=False)
    tim = lambda d: d[d.metric == "timely"]
    v = verdict(FROZEN, tim(tables["comparison"]), tim(tables["matched"]), tim(tables["per_fold"]), tim(tables["influence"]),
                "T-B two-threshold", "T-B single-timing", LABEL)
    v["frozen_sha256"] = digest
    (out_dir / "verdict.json").write_text(json.dumps(v, indent=2))
    lines = ["# Fair timing baseline", "", f"**{LABEL}.**", "", "## Verdict (timely sensitivity)", "", "```",
             json.dumps(v, indent=2), "```", "", "## Metrics", "", md_table(pd.DataFrame(metrics).drop(columns="label")),
             "", "## Matched consolidation-free FA/h", "", md_table(tables["matched"])]
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n")
    print(json.dumps(v, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--n-jobs", type=int, default=2)
    args = parser.parse_args()
    run(args.out_dir, args.n_jobs)


if __name__ == "__main__":
    main()
