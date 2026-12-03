"""Final evaluation of the frozen models from saved held-out predictions (no training, no threshold search).

    .venv/bin/python -m modeling.final_evaluation

Models (frozen 2026-11-29): A0 (baseline), C1, T-BD (PRIMARY, pre-specified E14), T-B and LGBM-TB (exploratory).
Operating points: each model's saved cross-fitted own-protocol selections at 1 and 0.5 FA/h, under the majority and
published (R330) references. No 0.25 FA/h selection exists; 0.25 FA/h appears only on descriptive threshold-sweep
curves. Primary results are causal: the existing postprocessing, no centred smoothing, no collar. Published-style
non-causal diagnostics (E24) are written to a separate table and never enter the primary tables.

Stage 0, reproduction gate: every operating point's pooled detections and false alarms must equal the saved values
(phase1/froc, phase2/froc, temporal_c1 per-patient, lgbm_channels/froc). Nothing else is written if it fails.

Alarm availability: the decision time of the second that completes the alarm (window end; past-only smoothing;
minimum duration), as modeling.events.match. The zero-phase preprocessing filters can use 0.75-1.75 s of later EEG
(METHODOLOGY.md 21.2), so timeliness is reported with every alarm time shifted by 0, +0.75 and +1.75 s.

Definitions (timeliness, from modeling.timing_baseline): standard = a flagged second inside the seizure (existing
protocol); new alarm = alarm time >= onset; timely = new alarm with alarm time <= seizure end; within X s = new alarm
<= onset + X; ongoing = credited by an alarm raised before onset; late only = detected, no ongoing alarm, first new
alarm after the seizure ends; consolidation-free false alarms as modeling.timing_baseline.
Seizure burden: annotated coverage = evaluable reference-seizure seconds inside flagged seconds; availability coverage
= reference-seizure seconds at or after the alarm time of an alarm whose span (first to last flagged second, merge
gaps included) contains them, i.e. without retrospective credit.

Error analysis (descriptive, held-out labels used only to describe; nothing is tuned). For T-B, T-BD and LGBM-TB at
1 FA/h, each missed reference event gets the FIRST matching category of:
  M1 crossing suppressed: some second of the event has smoothed score >= the fold threshold (the run was shorter than
     the minimum duration, so no alarm);
  M2 strong but brief: not M1; the unsmoothed score reaches the threshold inside the event (diluted by smoothing);
  M3 sustained subthreshold: not M1-M2; smoothed score >= the fold's background 99th percentile for at least
     min(12 s, the event's evaluable seconds);
  M4 evidence only after termination: not M1-M3; smoothed score >= threshold within 60 s after the event ends;
  M5 weak transient elevation: not M1-M4; smoothed score >= the fold's background 95th percentile somewhere;
  M6 no meaningful elevation: the rest.
Background percentiles: per fold and smoothing, the per-second smoothed scores of evaluable seconds no expert marked.
Detected but untimely events: L1 ongoing alarm only; L2 evidence during the seizure but confirmed after it ended.
Channel consistency of alarms (C1, T-B, T-BD, LGBM-TB, 1 FA/h, majority): per alarm, over the windows it spans, the
share of consecutive windows with the same top channel, distinct top channels per window, and the largest share of
windows in which one channel is >= its fold's channel background 99th percentile; AUROC true vs false alarms, with
alarm duration and peak score as comparators (descriptive).

Bootstrap: 2,000 patient resamples, NumPy seed 0, all 79 patients (events and false alarms resampled together).
Outputs: results/final_evaluation/tables/*.csv, data/*.parquet (for modeling.final_figures), manifest.json.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import time

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from modeling import short_fusion as sf
from modeling.common import REPO_ROOT, RESULTS_DIR
from modeling.dual_threshold import N_BOOT, SEED
from modeling.events import FA_TARGETS, PostProcessing, load_all_annotations, match, runs, smooth_scores
from modeling.phase1_froc import protocol_timelines
from modeling.protocols import MAJORITY, PUBLISHED
from modeling.tb_vs_tbd import DURATION_EDGES, DURATION_LABELS, EXCLUSIONS, agreement, predictions, selection
from modeling.temporal_c1 import MATCH_STEPS
from modeling.timing_baseline import WITHIN_S, alarms

OUT = RESULTS_DIR / "final_evaluation"
MODELS = ("A0", "C1", "T-BD", "T-B", "LGBM-TB")
ROLE = {"A0": "baseline", "C1": "E9 pre-specified", "T-BD": "PRIMARY (E14 pre-specified)", "T-B": "exploratory",
        "LGBM-TB": "exploratory"}
PROTOCOLS = (MAJORITY, PUBLISHED)
LOOKAHEAD_S = (0.0, 0.75, 1.75)
SHORT_S = 60
ERROR_MODELS = ("T-B", "T-BD", "LGBM-TB")
CHANNEL_SCORES = {"C1": "phase2/predictions/channel_scores_C1.npy", "T-B": "temporal_c1/predictions/channel_scores_T-B.npy",
                  "T-BD": "temporal_c1/predictions/channel_scores_T-BD.npy",
                  "LGBM-TB": "lgbm_channels/predictions/channel_scores_LGBM-TB.npy"}
SWEEP_FA = (0.25, 0.5, 1.0)


def saved_counts(model: str, protocol: str, target: float) -> tuple[int, int]:
    """(detected, protocol false alarms) as saved by the experiment that produced the selection."""
    if model in ("T-BD", "T-B"):
        t = pd.read_csv(RESULTS_DIR / "temporal_c1" / "per_patient.csv")
        t = t[(t.method == model) & (t.protocol == protocol) & np.isclose(t.fa_target, target)]
        return int(t.n_detected.sum()), int(t.n_false_alarms_protocol.sum())
    path, name = {"A0": ("phase1/froc", "SVC"), "C1": ("phase2/froc", "C1"), "LGBM-TB": ("lgbm_channels/froc", "LGBM-TB")}[model]
    p = pd.read_csv(RESULTS_DIR / path / "operating_points.csv")
    p = p[(p.model == name) & (p.protocol == protocol) & (p.choice == "own protocol") & (p.method == "postprocessed")
          & np.isclose(p.fa_target, target)]
    return int(p.n_detected.iloc[0]), int(p.n_false_alarms_protocol.iloc[0])


def operating_point(pred, annotations, protocol, assign, subjects) -> dict:
    """Per-event and per-alarm held-out outcomes of one model at one cross-fitted selection."""
    smoothings = {cfg.smooth for cfg, _ in assign.values()} | {1}
    tls, events = protocol_timelines(pred, annotations, protocol, smoothings)
    ev_rows, al_rows, sec_rows, bg_rows = [], [], [], []
    hours = {}
    for fold, (cfg, thr) in sorted(assign.items()):
        tl = tls[cfg.smooth].subset(tls[cfg.smooth].fold == fold)
        raw = tls[1].subset(tls[1].fold == fold)
        m = match(tl, thr, len(events), cfg.min_duration_s, cfg.merge_gap_s)
        fa = m["det_n_events"] == 0
        fa_protocol = fa & ~m["det_ambiguous"] if protocol.fa_lenient else fa
        ids = events.index[(events.fold == fold) & (events.evaluable_s > 0)]
        e = events.loc[ids, ["subject_id", "fold", "start_s", "end_s", "duration_s", "evaluable_s"]].copy()
        e["detected"] = m["event_detected"][ids]
        e["alarm_s"] = np.where(np.isfinite(m["event_alarm_s"][ids]), m["event_alarm_s"][ids], np.nan)
        # timeliness with the look-ahead bound (shifting the alarm later = shifting onsets and ends earlier)
        for la in LOOKAHEAD_S:
            shifted = events.assign(start_s=events.start_s - la, end_s=events.end_s - la)
            o = alarms(tl, shifted, thr, thr, cfg, protocol)
            tag = "" if la == 0 else f"_la{la:g}"
            e[f"timely{tag}"] = o["timely"][ids]
            for x in WITHIN_S:
                e[f"within_{x}{tag}"] = o[f"within_{x}"][ids]
            if la == 0:
                e["ongoing"] = o["ongoing"][ids]
                e["latency_s"] = np.where(np.isfinite(o["latency"][ids]), o["latency"][ids], np.nan)
                fa_cf = np.where(o["fa"], o["pieces"], 0)
                al_cf = pd.Series(fa_cf, index=tl.subject_id[o["det_start"]] if len(o["det_start"]) else []).groupby(level=0).sum()
            else:
                e[f"latency_s{tag}"] = np.where(np.isfinite(o["latency"][ids]), o["latency"][ids], np.nan)
        e["late_only"] = e.detected & ~e.ongoing & ~e.timely
        # seizure burden: annotated coverage and availability coverage
        ev_idx = tl.event
        ann_cov = np.bincount(ev_idx[m["on"] & tl.evaluable & (ev_idx >= 0)], minlength=len(events))
        avail = np.zeros(len(tl.score), bool)
        for s0, e0, a in zip(m["det_start"], m["det_end"], m["det_alarm_s"]):
            span = np.arange(s0, e0)
            avail[span[tl.second[span] >= a]] = True
        av_cov = np.bincount(ev_idx[avail & tl.evaluable & (ev_idx >= 0)], minlength=len(events))
        e["covered_s_annotated"] = ann_cov[ids]
        e["covered_s_available"] = av_cov[ids]
        # evidence summaries for the error analysis (per event, on this fold's smoothing and unsmoothed)
        bg = tl.evaluable & (ev_idx < 0) & ~tl.ambiguous
        q95, q99 = np.quantile(tl.score[bg], [0.95, 0.99])
        e["thr"], e["q95"], e["q99"] = thr, q95, q99
        bg_h = bg.sum() / 3600
        bg_rows.append({"fold": fold, "background_hours": bg_h,
                        "raw_crossing_runs_per_h": len(runs(bg & (raw.score >= thr))[0]) / bg_h,
                        "smoothed_crossing_runs_per_h": len(runs(bg & (tl.score >= thr))[0]) / bg_h,
                        "raw_background_seconds_share": float((raw.score[bg] >= thr).mean()),
                        "smoothed_background_seconds_share": float((tl.score[bg] >= thr).mean())})
        sm, rw = tl.score, raw.score
        max_s, max_r, n99, after = [], [], [], []
        for i, r in zip(ids, e.itertuples()):
            sec = np.flatnonzero((ev_idx == i) & tl.evaluable)
            max_s.append(np.nanmax(sm[sec]) if len(sec) else np.nan)
            max_r.append(np.nanmax(rw[sec]) if len(sec) else np.nan)
            n99.append(int((sm[sec] >= q99).sum()))
            last = sec.max() if len(sec) else 0
            win = np.arange(last + 1, min(last + 61, len(sm)))
            win = win[(tl.subject_id[win] == r.subject_id) & tl.evaluable[win]]
            after.append(bool((sm[win] >= thr).any()) if len(win) else False)
        e["max_smoothed"], e["max_raw"], e["n_s_above_q99"], e["crossing_after_end"] = max_s, max_r, n99, after
        ev_rows.append(e.rename_axis("event_row").reset_index())
        # alarms
        a = pd.DataFrame({"subject_id": tl.subject_id[m["det_start"]], "fold": fold,
                          "start_s": tl.second[m["det_start"]], "end_s": tl.second[m["det_end"] - 1] + 1,
                          "alarm_s": m["det_alarm_s"], "true": ~fa, "false_protocol": fa_protocol,
                          "peak": [np.nanmax(tl.score[s0:e0]) for s0, e0 in zip(m["det_start"], m["det_end"])]})
        al_rows.append(a)
        keep = tl.evaluable & ~tl.ambiguous if protocol.hours_agreed else tl.evaluable
        for sid, h in pd.Series(tl.subject_id[keep]).value_counts().items():
            hours[int(sid)] = h / 3600
        cf = al_cf.reindex(np.unique(tl.subject_id), fill_value=0)
        sec_rows.append(pd.DataFrame({"subject_id": cf.index, "fa_cf": cf.to_numpy()}))
    ev = pd.concat(ev_rows, ignore_index=True)
    al = pd.concat(al_rows, ignore_index=True)
    ev["agreement"] = agreement(ev, annotations).astype(str).to_numpy()
    ev["duration_bin"] = pd.cut(ev.duration_s, DURATION_EDGES, right=False, labels=DURATION_LABELS).astype(str)
    pat = pd.DataFrame({"subject_id": subjects})
    pat["hours"] = pat.subject_id.map(hours).fillna(0.0)
    pat["fold"] = pat.subject_id.map(pred.groupby("subject_id").fold.first())
    g = ev.groupby("subject_id")
    for col, src in (("n_events", None), ("n_detected", "detected"), ("n_timely", "timely")):
        pat[col] = pat.subject_id.map(g.size() if src is None else g[src].sum()).fillna(0).astype(int)
    short = ev.duration_s < SHORT_S
    pat["n_short"] = pat.subject_id.map(ev[short].groupby("subject_id").size()).fillna(0).astype(int)
    pat["n_detected_short"] = pat.subject_id.map(ev[short].groupby("subject_id").detected.sum()).fillna(0).astype(int)
    pat["n_timely_short"] = pat.subject_id.map(ev[short].groupby("subject_id").timely.sum()).fillna(0).astype(int)
    pat["n_fa"] = pat.subject_id.map(al[al.false_protocol].groupby("subject_id").size()).fillna(0).astype(int)
    pat["n_fa_cf"] = pat.subject_id.map(pd.concat(sec_rows).set_index("subject_id").fa_cf).fillna(0)
    pat["fa_s"] = pat.subject_id.map(al[al.false_protocol].assign(d=lambda d: d.end_s - d.start_s).groupby("subject_id").d.sum()).fillna(0)
    pat["alarm_s"] = pat.subject_id.map(al.assign(d=lambda d: d.end_s - d.start_s).groupby("subject_id").d.sum()).fillna(0)
    pat["seizure_s"] = pat.subject_id.map(g.evaluable_s.sum()).fillna(0)
    pat["covered_annotated_s"] = pat.subject_id.map(g.covered_s_annotated.sum()).fillna(0)
    pat["covered_available_s"] = pat.subject_id.map(g.covered_s_available.sum()).fillna(0)
    # threshold-sweep curve (descriptive)
    curve = sf.scored_curve(tls, events, assign, sf.reference_grid(tls, assign), protocol, MATCH_STEPS, subjects)
    return {"events": ev, "alarms": al, "patients": pat, "curve": curve, "background": pd.DataFrame(bg_rows)}


IDX = None


def boot(num: pd.Series, den: pd.Series) -> tuple[float, float, float]:
    """Point estimate and 95% patient-bootstrap interval of sum(num) / sum(den), indexed by subject_id."""
    global IDX
    n, d = num.to_numpy(float), den.to_numpy(float)
    if IDX is None or IDX.shape[1] != len(n):
        IDX = np.random.default_rng(SEED).integers(0, len(n), size=(N_BOOT, len(n)))
    with np.errstate(invalid="ignore", divide="ignore"):
        v = n[IDX].sum(1) / d[IDX].sum(1)
    lo, hi = np.nanpercentile(v, [2.5, 97.5])
    return (n.sum() / d.sum() if d.sum() else np.nan), float(lo), float(hi)


def per_patient(ev: pd.DataFrame, subjects, col: str, mask=None) -> tuple[pd.Series, pd.Series]:
    e = ev if mask is None else ev[mask]
    g = e.groupby("subject_id")
    return (g[col].sum().reindex(subjects, fill_value=0).astype(float), g.size().reindex(subjects, fill_value=0).astype(float))


def summary_row(key: dict, op: dict, subjects, exclude=()) -> dict:
    keep = ~np.isin(subjects, list(exclude))
    sub = subjects[keep]
    ev = op["events"][op["events"].subject_id.isin(sub)]
    pat = op["patients"].set_index("subject_id").loc[sub]
    short = ev.duration_s < SHORT_S
    row = dict(key)
    for name, col, mask in (("sensitivity", "detected", None), ("sensitivity_short", "detected", short),
                            ("sensitivity_long", "detected", ~short), ("timely", "timely", None),
                            ("timely_short", "timely", short)):
        num, den = per_patient(ev, sub, col, mask)
        row[name], row[f"{name}_ci_low"], row[f"{name}_ci_high"] = boot(num, den)
    row["n_events"] = len(ev)
    row["n_detected"] = int(ev.detected.sum())
    row["fa_per_h"], row["fa_per_h_ci_low"], row["fa_per_h_ci_high"] = boot(pat.n_fa, pat.hours)
    row["n_false_alarms"] = int(pat.n_fa.sum())
    row["fa_per_h_cf"] = pat.n_fa_cf.sum() / pat.hours.sum()
    row["patients_with_events_none_detected"] = int(((pat.n_events > 0) & (pat.n_detected == 0)).sum())
    row["seizure_burden_annotated"], row["burden_annotated_ci_low"], row["burden_annotated_ci_high"] = boot(pat.covered_annotated_s, pat.seizure_s)
    row["seizure_burden_available"], row["burden_available_ci_low"], row["burden_available_ci_high"] = boot(pat.covered_available_s, pat.seizure_s)
    return row


def git_head() -> str:
    return subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True).stdout.strip()


def run() -> None:
    t0 = time.time()
    (OUT / "tables").mkdir(parents=True, exist_ok=True)
    (OUT / "data").mkdir(parents=True, exist_ok=True)
    preds = {m: predictions(m) for m in MODELS}
    ref = preds["A0"]
    for m, p in preds.items():
        for col in ("subject_id", "start_s", "end_s", "label", "eligible", "fold"):
            if not np.array_equal(p[col].to_numpy(), ref[col].to_numpy()):
                raise SystemExit(f"{m}: predictions not row-aligned ({col})")
    annotations = load_all_annotations(ref.subject_id.unique())
    subjects = np.sort(ref.subject_id.unique())

    ops, gate = {}, []
    for protocol in PROTOCOLS:
        for target in FA_TARGETS:
            for m in MODELS:
                op = operating_point(preds[m], annotations, protocol, selection(m, protocol, target), subjects)
                ops[m, protocol.name, target] = op
                here = (int(op["events"].detected.sum()), int(op["patients"].n_fa.sum()))
                saved = saved_counts(m, protocol.name, target)
                gate.append({"model": m, "protocol": protocol.name, "fa_target": target, "saved": str(saved),
                             "here": str(here), "passed": here == saved})
                print(f"{m} {protocol.name} {target}: {here} vs saved {saved}", flush=True)
    gate = pd.DataFrame(gate)
    gate.to_csv(OUT / "tables" / "gate.csv", index=False)
    if not gate.passed.all():
        raise SystemExit("reproduction gate failed; no other output written")

    overall, robust, strata, timeliness, burden_pat, sweep, lat_pairs = [], [], [], [], [], [], []
    for (m, prot, target), op in ops.items():
        key = {"model": m, "role": ROLE[m], "protocol": prot, "fa_target": target,
               "operating_point": "cross-fitted saved selection"}
        overall.append(summary_row(key, op, subjects))
        for label, excl in EXCLUSIONS.items():
            robust.append({**summary_row(key, op, subjects, excl), "exclusion": label})
        ev, pat = op["events"], op["patients"]
        for dim in ("duration_bin", "agreement"):
            for level in sorted(ev[dim].unique()):
                mask = ev[dim] == level
                row = {**key, "dimension": dim, "level": level, "n_events": int(mask.sum()),
                       "n_patients": int(ev[mask].subject_id.nunique())}
                for name, col in (("sensitivity", "detected"), ("timely", "timely")):
                    num, den = per_patient(ev, subjects, col, mask)
                    row[name], row[f"{name}_ci_low"], row[f"{name}_ci_high"] = boot(num, den)
                strata.append(row)
        det = ev[ev.detected]
        short = ev.duration_s < SHORT_S
        trow = {**key, "n_events": len(ev), "standard": ev.detected.mean(), "timely": ev.timely.mean(),
                "timely_short": ev[short].timely.mean(), "timely_long": ev[~short].timely.mean(),
                **{f"within_{x}_s": ev[f"within_{x}"].mean() for x in WITHIN_S},
                "latency_median_s": det.latency_s.median(), "latency_q25_s": det.latency_s.quantile(0.25),
                "latency_q75_s": det.latency_s.quantile(0.75),
                "detected_ongoing_share": float((det.ongoing).mean()) if len(det) else np.nan,
                "detected_late_only_share": float(det.late_only.mean()) if len(det) else np.nan,
                "n_ongoing": int((ev.detected & ev.ongoing).sum()), "n_late_only": int(ev.late_only.sum()),
                "fa_per_h": pat.n_fa.sum() / pat.hours.sum(), "fa_per_h_cf": pat.n_fa_cf.sum() / pat.hours.sum(),
                "fa_duration_s_per_h": pat.fa_s.sum() / pat.hours.sum(),
                "alarm_burden_s_per_h": pat.alarm_s.sum() / pat.hours.sum()}
        for la in LOOKAHEAD_S[1:]:
            tag = f"_la{la:g}"
            trow[f"timely{tag}"] = ev[f"timely{tag}"].mean()
            trow[f"timely_short{tag}"] = ev[short][f"timely{tag}"].mean()
            for x in WITHIN_S:
                trow[f"within_{x}_s{tag}"] = ev[f"within_{x}{tag}"].mean()
            trow[f"latency_median_s{tag}"] = det[f"latency_s{tag}"].median()
        timeliness.append(trow)
        with np.errstate(invalid="ignore", divide="ignore"):
            burden_pat.append(pat.assign(**key, burden_annotated=pat.covered_annotated_s / pat.seizure_s,
                                         burden_available=pat.covered_available_s / pat.seizure_s,
                                         sensitivity=pat.n_detected / pat.n_events,
                                         fa_per_h=pat.n_fa / pat.hours))
        pooled = sf._pooled_curve(op["curve"], np.arange(len(subjects)))
        for fa in SWEEP_FA:
            sweep.append({"model": m, "protocol": prot, "selection_target": target,
                          "kind": "DESCRIPTIVE threshold sweep (all folds moved together; not a cross-fitted selection)",
                          "fa_per_h": fa, "sensitivity": sf.interpolate_sensitivity(pooled["fa"], pooled["sensitivity"], fa),
                          "sensitivity_short": sf.interpolate_sensitivity(pooled["fa"], pooled["short"], fa)})
    # paired latency on commonly detected seizures (each model vs T-BD), new alarms only
    for prot in ("majority", "published"):
        for target in FA_TARGETS:
            base = ops["T-BD", prot, target]["events"].set_index("event_row")
            for m in MODELS:
                if m == "T-BD":
                    continue
                other = ops[m, prot, target]["events"].set_index("event_row")
                both = base.join(other[["latency_s"]], rsuffix="_m", how="inner")
                both = both[np.isfinite(both.latency_s) & np.isfinite(both.latency_s_m)]
                d = (both.latency_s_m - both.latency_s).to_numpy()
                pos = np.searchsorted(subjects, both.subject_id.to_numpy())
                rng = np.random.default_rng(SEED)
                meds = []
                groups = [d[pos == i] for i in range(len(subjects))]
                for _ in range(N_BOOT):
                    pick = rng.integers(0, len(subjects), len(subjects))
                    x = np.concatenate([groups[i] for i in pick])
                    meds.append(np.median(x) if len(x) else np.nan)
                lo, hi = np.nanpercentile(meds, [2.5, 97.5])
                lat_pairs.append({"model": m, "reference": "T-BD", "protocol": prot, "fa_target": target,
                                  "n_both": len(d), "median_difference_s": float(np.median(d)) if len(d) else np.nan,
                                  "ci_low": float(lo), "ci_high": float(hi),
                                  "share_earlier": float((d < 0).mean()) if len(d) else np.nan})
    write = lambda df, name: pd.DataFrame(df).to_csv(OUT / "tables" / f"{name}.csv", index=False)
    write(overall, "overall"); write(robust, "robustness"); write(strata, "strata"); write(timeliness, "timeliness")
    write(sweep, "low_fa_sweep"); write(lat_pairs, "latency_pairs")
    pd.concat(burden_pat).to_csv(OUT / "tables" / "patients.csv", index=False)
    write([{"fa_target": 0.25, "cross_fitted_selection_available": False,
            "required": "modeling.phase1_froc.run_model with FA target 0.25 for each model and reference (about 4 min "
                        "per model and reference, ~40 min for 5 models x 2 references); not run: needs approval"}],
          "low_fa_selection_status")

    pairwise_saved().to_csv(OUT / "tables" / "pairwise_saved.csv", index=False)
    published_style(preds, annotations, subjects).to_csv(OUT / "tables" / "published_style.csv", index=False)
    pd.concat([op["background"].assign(model=m, protocol=prot, fa_target=t)
               for (m, prot, t), op in ops.items() if m in ERROR_MODELS]).to_csv(
        OUT / "tables" / "background_crossings.csv", index=False)
    missed, late = error_analysis(ops)
    missed.to_csv(OUT / "tables" / "missed_categories.csv", index=False)
    late.to_csv(OUT / "tables" / "untimely_categories.csv", index=False)
    channel_consistency(preds, ops).to_csv(OUT / "tables" / "channel_consistency.csv", index=False)

    for (m, prot, target), op in ops.items():
        tag = f"{m}__{prot}__{target:g}"
        op["events"].assign(model=m, protocol=prot, fa_target=target).to_parquet(OUT / "data" / f"events__{tag}.parquet", index=False)
        op["alarms"].assign(model=m, protocol=prot, fa_target=target).to_parquet(OUT / "data" / f"alarms__{tag}.parquet", index=False)
        c = op["curve"]
        pooled = sf._pooled_curve(c, np.arange(len(subjects)))
        pd.DataFrame({"step": c.steps, "fa_per_h": pooled["fa"], "sensitivity": pooled["sensitivity"],
                      "sensitivity_short": pooled["short"], "sensitivity_long": pooled["long"] if "long" in pooled else np.nan}
                     ).to_parquet(OUT / "data" / f"curve__{tag}.parquet", index=False)
    inputs = sorted({*(RESULTS_DIR.glob("predictions_SVC_set2.parquet")), RESULTS_DIR / "phase2/predictions/predictions_C1_phase2.parquet",
                     RESULTS_DIR / "temporal_c1/predictions/predictions_T-BD.parquet", RESULTS_DIR / "temporal_c1/predictions/predictions_T-B.parquet",
                     RESULTS_DIR / "lgbm_channels/predictions/predictions_LGBM-TB.parquet"})
    (OUT / "manifest.json").write_text(json.dumps({
        "git_head": git_head(), "minutes": round((time.time() - t0) / 60, 1), "n_boot": N_BOOT, "seed": SEED,
        "models": {m: ROLE[m] for m in MODELS}, "lookahead_bounds_s": LOOKAHEAD_S,
        "inputs_sha256": {str(p.relative_to(REPO_ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs}},
        indent=2))
    print(f"done in {(time.time() - t0) / 60:.1f} min")


def pairwise_saved() -> pd.DataFrame:
    """Key saved pairwise comparisons (no recomputation), with their source files."""
    rows = []
    c = pd.read_csv(RESULTS_DIR / "phase2" / "comparison.csv")
    for r in c[(c.arm == "C1") & (c.reference == "A0")].itertuples():
        rows.append({"comparison": "C1 - A0 (E9, pre-specified at majority 1 FA/h)", "protocol": r.protocol,
                     "fa_target": r.fa_target, "point": "selected", "d_sensitivity": r.d_sensitivity,
                     "ci_low": r.d_sensitivity_ci_low, "ci_high": r.d_sensitivity_ci_high, "source": "results/phase2/comparison.csv"})
    for path, arm, ref, name in (("temporal_c1/matched_fa.csv", "T-BD", "C1", "T-BD - C1 (E14, pre-specified: short at matched FA)"),
                                 ("tb_vs_tbd/matched_fa.csv", "T-B", "T-BD", "T-B - T-BD (E18)"),
                                 ("lgbm_channels/matched_fa.csv", "LGBM-TB", "T-B", "LGBM-TB - SVC T-B (E19)")):
        m = pd.read_csv(RESULTS_DIR / path)
        armcol = "method" if "method" in m else "arm"
        m = m[(m[armcol] == arm) & (m.reference == ref) & (m.fa_point == "lowest_realised")]
        if "analysis" in m:
            m = m[m.analysis == "all_patients"]
        if "exclusion" in m:
            m = m[m.exclusion == "all patients"]
        for r in m.itertuples():
            rows.append({"comparison": name, "protocol": r.protocol, "fa_target": r.fa_target,
                         "point": f"matched {r.fa_value:.3f} FA/h", "d_sensitivity": r.d_sensitivity,
                         "ci_low": r.d_sensitivity_ci_low, "ci_high": r.d_sensitivity_ci_high,
                         "d_short": getattr(r, "d_sensitivity_short", getattr(r, "d_short", np.nan)),
                         "source": f"results/{path}"})
    return pd.DataFrame(rows)


def published_style(preds, annotations, subjects) -> pd.DataFrame:
    rows = []
    for m, p in preds.items():
        for name, q in (("raw causal", p), ("causal mean 7", smooth_scores(p, 7)), ("CENTRED mean 7 (uses future data)", centred(p, 7))):
            tls, _ = protocol_timelines(q, annotations, PUBLISHED, {1})
            tl = tls[1]
            pos = tl.event >= 0
            keep = tl.evaluable & (pos | (~pos & ~tl.ambiguous))
            y, s, sid = pos[keep], tl.score[keep], tl.subject_id[keep]
            per = [roc_auc_score(y[sid == k], s[sid == k]) for k in np.unique(sid) if y[sid == k].any() and (~y[sid == k]).any()]
            rows.append({"kind": "per-second AUC, published reference", "model": m, "scores": name,
                         "pooled": roc_auc_score(y, s), "median_patient": float(np.median(per)),
                         "q25": float(np.percentile(per, 25)), "q75": float(np.percentile(per, 75)), "n_patients": len(per),
                         "label": "PUBLISHED-STYLE DIAGNOSTIC" if "CENTRED" in name else "causal"})
    for m in MODELS:
        for cn in (0, 7, 23):
            sens, fdh, fd_s = collar(preds[m], annotations, selection(m, PUBLISHED, 1.0), cn)
            rows.append({"kind": "event metrics, published reference, 1 FA/h selection", "model": m,
                         "scores": f"collar {cn} s" + (" (PUBLISHED-STYLE, retrospective)" if cn else " (primary)"),
                         "pooled": sens, "median_patient": np.nan, "fd_per_h": fdh, "fd_s_per_h": fd_s,
                         "label": "primary" if cn == 0 else "PUBLISHED-STYLE DIAGNOSTIC"})
    return pd.DataFrame(rows)


def centred(p: pd.DataFrame, k: int) -> pd.DataFrame:
    q = p.sort_values(["subject_id", "start_s"]).copy()
    e = q.eligible.astype(bool)
    q["score"] = q.score.where(e).groupby(q.subject_id).transform(
        lambda s: s.rolling(k, center=True, min_periods=1).mean()).where(e, q.score)
    return q


def collar(pred, annotations, assign, cn) -> tuple[float, float, float]:
    """Pooled sensitivity, FD/h and FD seconds per hour, published reference, with each detection's end extended by
    cn s (retrospective published-style collar); cn = 0 reproduces the saved primary result."""
    tls, events = protocol_timelines(pred, annotations, PUBLISHED, {cfg.smooth for cfg, _ in assign.values()})
    ref = next(iter(tls.values()))
    n = len(ref.subject_id)
    hours = (ref.evaluable & ~ref.ambiguous).sum() / 3600
    on, ends = np.zeros(n, bool), []
    for fold, (cfg, threshold) in sorted(assign.items()):
        tl = tls[cfg.smooth]
        pos = np.flatnonzero(tl.fold == fold)
        m = match(tl.subset(tl.fold == fold), threshold, len(events), cfg.min_duration_s, cfg.merge_gap_s)
        on[pos[m["on"]]] = True
        ends += zip(pos[m["det_start"]], pos[m["det_end"] - 1] + 1)
    spans = []
    for s0, e0 in ends:
        e1 = e0
        while e1 < min(e0 + cn, n) and ref.subject_id[e1] == ref.subject_id[e0 - 1]:
            e1 += 1
        on[e0:e1] = True
        spans.append([s0, e1])
    merged = []
    for s0, e1 in sorted(spans):
        if merged and s0 < merged[-1][1] and ref.subject_id[s0] == ref.subject_id[merged[-1][0]]:
            merged[-1][1] = max(merged[-1][1], e1)
        else:
            merged.append([s0, e1])
    det = np.zeros(len(events), bool)
    n_fd, fd_s = 0, 0
    for s0, e1 in merged:
        idx = np.flatnonzero(on[s0:e1]) + s0
        hit = np.unique(ref.event[idx][ref.event[idx] >= 0])
        if len(hit):
            det[hit] = True
        elif not ref.ambiguous[idx].any():
            n_fd += 1
            fd_s += len(idx)
    ok = events.evaluable_s.to_numpy() > 0
    return float(det[ok].mean()), n_fd / hours, fd_s / hours


def categorise(e: pd.DataFrame) -> pd.Series:
    missed = ~e.detected
    need = np.minimum(12, e.evaluable_s)
    cat = np.select([missed & (e.max_smoothed >= e.thr), missed & (e.max_raw >= e.thr),
                     missed & (e.n_s_above_q99 >= need), missed & e.crossing_after_end,
                     missed & (e.max_smoothed >= e.q95), missed],
                    ["M1 crossing suppressed by minimum duration", "M2 strong but brief (raw only)",
                     "M3 sustained subthreshold", "M4 evidence only after termination", "M5 weak transient elevation",
                     "M6 no meaningful elevation"], default="detected")
    return pd.Series(cat, index=e.index)


def error_analysis(ops) -> tuple[pd.DataFrame, pd.DataFrame]:
    missed_rows, late_rows = [], []
    for m in ERROR_MODELS:
        for prot in ("majority", "published"):
            e = ops[m, prot, 1.0]["events"].copy()
            e["category"] = categorise(e)
            ops[m, prot, 1.0]["events"]["category"] = e.category
            miss = e[e.category != "detected"]
            for dim in ("all", "duration_bin", "agreement", "fold", "subject_id"):
                groups = [("all", miss)] if dim == "all" else list(miss.groupby(dim))
                for level, g in groups:
                    for cat, n in g.category.value_counts().items():
                        missed_rows.append({"model": m, "protocol": prot, "fa_target": 1.0, "dimension": dim,
                                            "level": str(level), "category": cat, "n": int(n),
                                            "n_missed_in_level": len(g)})
            det = e[e.detected & ~e.timely]
            lcat = np.where(det.ongoing, "L1 ongoing alarm only (raised before onset)",
                            "L2 evidence during the seizure, confirmed after it ended")
            for dim in ("all", "duration_bin"):
                groups = [("all", det.assign(c=lcat))] if dim == "all" else list(det.assign(c=lcat).groupby(dim))
                for level, g in groups:
                    for cat, n in g.c.value_counts().items():
                        late_rows.append({"model": m, "protocol": prot, "fa_target": 1.0, "dimension": dim,
                                          "level": str(level), "category": cat, "n": int(n),
                                          "n_detected_untimely_in_level": len(g)})
    return pd.DataFrame(missed_rows), pd.DataFrame(late_rows)


def channel_consistency(preds, ops) -> pd.DataFrame:
    rows = []
    for m, path in CHANNEL_SCORES.items():
        ch = np.load(RESULTS_DIR / path)
        p = preds[m]
        fold = p.fold.to_numpy()
        valid = np.isfinite(ch)
        label0 = (p.label.to_numpy() == 0) & p.eligible.to_numpy(bool)
        q99 = np.full(ch.shape[1], np.nan)
        thr_fold = {f: np.nanquantile(np.where(valid & label0[:, None] & (fold == f)[:, None], ch, np.nan), 0.99, axis=0)
                    for f in range(5)}
        al = ops[m, "majority", 1.0]["alarms"]
        feats = []
        sid, st, en = p.subject_id.to_numpy(), p.start_s.to_numpy(), p.end_s.to_numpy()
        for r in al.itertuples():
            w = np.flatnonzero((sid == r.subject_id) & (st < r.end_s) & (en > r.start_s) & p.eligible.to_numpy(bool))
            if len(w) == 0:
                continue
            s = np.where(valid[w], ch[w], -np.inf)
            top = s.argmax(1)
            stab = float((top[1:] == top[:-1]).mean()) if len(top) > 1 else 1.0
            above = (np.where(valid[w], ch[w], -np.inf) >= thr_fold[int(r.fold)][None, :])
            persist = float(above.mean(0).max())
            feats.append({"fold": int(r.fold), "true": bool(r.true), "false": bool(r.false_protocol), "duration_s": r.end_s - r.start_s,
                          "peak": r.peak, "top_channel_stability": stab,
                          "distinct_top_per_window": len(np.unique(top)) / len(top), "max_channel_persistence": persist,
                          "n_windows": len(w)})
        f = pd.DataFrame(feats)
        f = f[f.true | f.false]
        from sklearn.linear_model import LogisticRegression
        for name, cols in (("peak + log duration", ["peak", "logd"]), ("peak + log duration + persistence", ["peak", "logd", "max_channel_persistence"])):
            X = f.assign(logd=np.log1p(f.duration_s))[cols].to_numpy()
            pr = np.zeros(len(f))
            for k in range(5):
                tr, te = (f.fold != k).to_numpy(), (f.fold == k).to_numpy()
                if te.any() and f.true[tr].nunique() == 2:
                    pr[te] = LogisticRegression(max_iter=1000).fit(X[tr], f.true[tr]).predict_proba(X[te])[:, 1]
            rows.append({"model": m, "protocol": "majority", "fa_target": 1.0, "metric": f"cross-fitted logistic: {name}",
                         "n_true": int(f.true.sum()), "n_false": int(f.false.sum()), "median_true": np.nan, "median_false": np.nan,
                         "auroc_true_vs_false": roc_auc_score(f.true, pr), "spearman_with_duration": np.nan,
                         "label": "DESCRIPTIVE, cross-fitted by outer fold; not a detector"})
        for col in ("top_channel_stability", "distinct_top_per_window", "max_channel_persistence", "duration_s", "peak"):
            single = f[f.n_windows >= 2] if col == "top_channel_stability" else f
            rows.append({"model": m, "protocol": "majority", "fa_target": 1.0, "metric": col,
                         "n_true": int(single.true.sum()), "n_false": int(single.false.sum()),
                         "median_true": single[single.true][col].median(), "median_false": single[single.false][col].median(),
                         "auroc_true_vs_false": roc_auc_score(single.true, single[col]) if single.true.nunique() == 2 else np.nan,
                         "spearman_with_duration": single[col].corr(single.duration_s, method="spearman"),
                         "label": "DESCRIPTIVE (held-out labels; nothing tuned)"})
    return pd.DataFrame(rows)


EXT_OUT = OUT / "extended"
EXT_TARGETS = (0.25, 0.5, 1.0, 1.25, 1.5, 1.75)
FA_LIMIT = 2.0
EXT_LABEL = "EXPLORATORY additional operating point (cross-fitted selection; not pre-specified)"
_EXT_SEL = None


def ext_selection(model: str, protocol, target: float) -> dict:
    """{fold: (configuration, threshold)} from results/operating_points/selected.csv (0.5 and 1 equal the saved ones)."""
    global _EXT_SEL
    if _EXT_SEL is None:
        _EXT_SEL = pd.read_csv(RESULTS_DIR / "operating_points" / "selected.csv")
    s = _EXT_SEL[(_EXT_SEL.model == model) & (_EXT_SEL.protocol == protocol.name) & np.isclose(_EXT_SEL.fa_target, target)
                 & (_EXT_SEL.method == "postprocessed")]
    if len(s) != 5:
        raise SystemExit(f"{model} {protocol.name} {target}: expected 5 folds in operating_points/selected.csv")
    return {int(r.fold): (PostProcessing(int(r.smooth), int(r.min_duration_s), int(r.merge_gap_s)), float(r.threshold))
            for r in s.itertuples()}


def exceeds(fa: float, fa_cf: float) -> str:
    flags = [n for n, v in (("standard", fa), ("consolidation-free", fa_cf)) if v >= FA_LIMIT]
    return "EXCEEDS 2 FA/h (" + ", ".join(flags) + ")" if flags else "below 2 FA/h"


def op_row(key: dict, op: dict, subjects, exclude=()) -> dict:
    row = summary_row(key, op, subjects, exclude)
    keep = ~np.isin(subjects, list(exclude))
    ev = op["events"][op["events"].subject_id.isin(subjects[keep])]
    pat = op["patients"].set_index("subject_id").loc[subjects[keep]]
    det = ev[ev.detected]
    for x in WITHIN_S:
        row[f"within_{x}_s"] = ev[f"within_{x}"].mean()
    row["latency_median_s"] = det.latency_s.median()
    row["latency_q25_s"], row["latency_q75_s"] = det.latency_s.quantile(0.25), det.latency_s.quantile(0.75)
    row["fa_duration_s_per_h"] = pat.fa_s.sum() / pat.hours.sum()
    row["alarm_burden_s_per_h"] = pat.alarm_s.sum() / pat.hours.sum()
    fa_p = pat.n_fa / pat.hours.where(pat.hours > 0)
    row.update(patients_no_fa=int((pat.n_fa == 0).sum()), patients_fa_gt1=int((fa_p > 1).sum()),
               patients_fa_gt2=int((fa_p > 2).sum()), patient_fa_p75=float(fa_p.quantile(0.75)),
               patient_fa_p90=float(fa_p.quantile(0.9)), patient_fa_max=float(fa_p.max()))
    row["constraint"] = exceeds(row["fa_per_h"], row["fa_per_h_cf"])
    return row


def paired_delta(ev_a, ev_b, subjects, col: str, mask_fn=None) -> tuple[float, float, float]:
    """B - A difference of a pooled event proportion, 95% paired patient-bootstrap CI."""
    def counts(ev):
        e = ev if mask_fn is None else ev[mask_fn(ev)]
        g = e.groupby("subject_id")
        return g[col].sum().reindex(subjects, fill_value=0).to_numpy(float), g.size().reindex(subjects, fill_value=0).to_numpy(float)
    na, da = counts(ev_a)
    nb, db = counts(ev_b)
    idx = np.random.default_rng(SEED).integers(0, len(subjects), size=(N_BOOT, len(subjects)))
    with np.errstate(invalid="ignore", divide="ignore"):
        v = nb[idx].sum(1) / db[idx].sum(1) - na[idx].sum(1) / da[idx].sum(1)
    lo, hi = np.nanpercentile(v, [2.5, 97.5])
    return nb.sum() / db.sum() - na.sum() / da.sum(), float(lo), float(hi)


def compare_ops(key: dict, a: dict, b: dict, subjects) -> dict:
    """Operating point B against A for one model and reference: gross and net changes."""
    ea, eb = a["events"].set_index("event_row"), b["events"].set_index("event_row")
    eb = eb.loc[ea.index]
    short = ea.duration_s < SHORT_S
    gained, lost = eb.detected & ~ea.detected, ea.detected & ~eb.detected
    tg, tl = eb.timely & ~ea.timely, ea.timely & ~eb.timely
    fa_a, fa_b = a["patients"].n_fa.sum(), b["patients"].n_fa.sum()
    cf_a, cf_b = a["patients"].n_fa_cf.sum(), b["patients"].n_fa_cf.sum()
    hours = a["patients"].hours.sum()
    d_fa = fa_b - fa_a
    net_by_patient = (gained.astype(int) - lost.astype(int)).groupby(ea.subject_id).sum()
    net = int(gained.sum() - lost.sum())
    both = ea.latency_s.notna() & eb.latency_s.notna()
    burden = lambda op, c: op["patients"][c].sum() / op["patients"].seizure_s.sum()
    row = {**key, "fa_per_h_a": fa_a / hours, "fa_per_h_b": fa_b / hours, "fa_cf_per_h_a": cf_a / hours, "fa_cf_per_h_b": cf_b / hours,
           "fa_monotonic": bool(d_fa >= 0),
           "gross_gained": int(gained.sum()), "lost": int(lost.sum()), "net_gained": net,
           "gross_gained_short": int((gained & short).sum()), "lost_short": int((lost & short).sum()),
           "net_gained_short": int((gained & short).sum() - (lost & short).sum()),
           "timely_gross_gained": int(tg.sum()), "timely_lost": int(tl.sum()), "timely_net_gained": int(tg.sum() - tl.sum()),
           "added_false_alarms": int(d_fa), "added_false_alarms_cf": float(cf_b - cf_a),
           "net_detections_per_added_fa": net / d_fa if d_fa > 0 else np.nan,
           "gross_detections_per_added_fa": gained.sum() / d_fa if d_fa > 0 else np.nan,
           "net_timely_per_added_fa": (tg.sum() - tl.sum()) / d_fa if d_fa > 0 else np.nan,
           "latency_median_change_s_both": float((eb.latency_s - ea.latency_s)[both].median()) if both.any() else np.nan,
           "burden_available_change": burden(b, "covered_available_s") - burden(a, "covered_available_s"),
           "burden_annotated_change": burden(b, "covered_annotated_s") - burden(a, "covered_annotated_s"),
           "n_patients_net_gain": int((net_by_patient > 0).sum()), "n_patients_net_loss": int((net_by_patient < 0).sum()),
           "top_patient": int(net_by_patient.idxmax()) if net > 0 else None,
           "top_patient_share_of_net": float(net_by_patient.max() / net) if net > 0 else np.nan,
           "label": EXT_LABEL}
    for name, col, fn in (("d_sensitivity", "detected", None), ("d_sensitivity_short", "detected", lambda e: e.duration_s < SHORT_S),
                          ("d_timely", "timely", None), ("d_timely_short", "timely", lambda e: e.duration_s < SHORT_S)):
        row[name], row[f"{name}_ci_low"], row[f"{name}_ci_high"] = paired_delta(a["events"], b["events"], subjects,
                                                                               col, fn)
    for label, excl in (("without 16", (16,)), ("without 41", (41,)), ("without 16 and 41", (16, 41))):
        keep = ~ea.subject_id.isin(excl)
        row[f"d_sensitivity_{label.replace(' ', '_')}"] = eb.detected[keep].mean() - ea.detected[keep].mean()
    return row


def recovery_rows(ops) -> list[dict]:
    """Missed seizures at 1 FA/h, with their FIXED 1 FA/h categories, tracked at every other operating point."""
    rows = []
    for m in ERROR_MODELS:
        for prot in ("majority", "published"):
            base = ops[m, prot, 1.0]["events"].set_index("event_row")
            cat = categorise(base.reset_index()).set_axis(base.index)
            fa1 = ops[m, prot, 1.0]["patients"].n_fa.sum()
            for t in EXT_TARGETS:
                if t == 1.0:
                    continue
                e = ops[m, prot, t]["events"].set_index("event_row").loc[base.index]
                lost = base.detected & ~e.detected
                for c in sorted(set(cat) - {"detected"}):
                    sel = cat == c
                    for length, lm in (("all", np.ones(len(base), bool)), ("short", base.duration_s < SHORT_S),
                                       ("long", base.duration_s >= SHORT_S)):
                        s2 = sel & lm
                        n = int(s2.sum())
                        if n == 0:
                            continue
                        r = e[s2]
                        rows.append({"model": m, "protocol": prot, "fa_target": t, "category_at_1_fa_h": c, "length": length,
                                     "n_missed_at_1": n, "recovered": int(r.detected.sum()),
                                     "recovered_share": float(r.detected.mean()), "recovered_timely": int(r.timely.sum()),
                                     **{f"recovered_within_{x}_s": int(r[f"within_{x}"].sum()) for x in WITHIN_S},
                                     "previously_detected_lost": int(lost.sum()),
                                     "added_false_alarms_vs_1": int(ops[m, prot, t]["patients"].n_fa.sum() - fa1),
                                     "label": EXT_LABEL})
    return rows


def run_extended() -> None:
    t0 = time.time()
    EXT_OUT.mkdir(parents=True, exist_ok=True)
    preds = {m: predictions(m) for m in MODELS}
    annotations = load_all_annotations(preds["A0"].subject_id.unique())
    subjects = np.sort(preds["A0"].subject_id.unique())
    ops, gate = {}, []
    for protocol in PROTOCOLS:
        for t in EXT_TARGETS:
            for m in MODELS:
                op = operating_point(preds[m], annotations, protocol, ext_selection(m, protocol, t), subjects)
                ops[m, protocol.name, t] = op
                if t in (0.5, 1.0):
                    here = (int(op["events"].detected.sum()), int(op["patients"].n_fa.sum()))
                    saved = saved_counts(m, protocol.name, t)
                    gate.append({"model": m, "protocol": protocol.name, "fa_target": t, "saved": str(saved),
                                 "here": str(here), "passed": here == saved})
            print(f"{protocol.name} {t}: done ({(time.time() - t0) / 60:.1f} min)", flush=True)
    gate = pd.DataFrame(gate)
    gate.to_csv(EXT_OUT / "gate.csv", index=False)
    if not gate.passed.all():
        raise SystemExit("saved 0.5 / 1 FA/h results not reproduced; nothing else written")
    overall, robust, vs1, marginal = [], [], [], []
    for (m, prot, t), op in ops.items():
        key = {"model": m, "role": ROLE[m], "protocol": prot, "fa_target": t,
               "operating_point": "pre-specified primary" if (m == "T-BD" and t == 1.0) else
               ("saved selection" if t in (0.5, 1.0) else EXT_LABEL)}
        overall.append(op_row(key, op, subjects))
        for label, excl in EXCLUSIONS.items():
            if excl:
                robust.append({**op_row(key, op, subjects, excl), "exclusion": label})
    order = list(EXT_TARGETS)
    for m in MODELS:
        for prot in ("majority", "published"):
            for t in order:
                if t != 1.0:
                    vs1.append(compare_ops({"model": m, "protocol": prot, "from": 1.0, "to": t}, ops[m, prot, 1.0], ops[m, prot, t], subjects))
            for a, b in zip(order[:-1], order[1:]):
                marginal.append(compare_ops({"model": m, "protocol": prot, "from": a, "to": b}, ops[m, prot, a], ops[m, prot, b], subjects))
    overall = pd.DataFrame(overall)
    overall.to_csv(EXT_OUT / "operating_points.csv", index=False)
    pd.DataFrame(robust).to_csv(EXT_OUT / "robustness.csv", index=False)
    pd.DataFrame(vs1).to_csv(EXT_OUT / "tradeoff_vs_1fa.csv", index=False)
    pd.DataFrame(marginal).to_csv(EXT_OUT / "marginal.csv", index=False)
    pd.DataFrame(recovery_rows(ops)).to_csv(EXT_OUT / "recovery_fixed_categories.csv", index=False)
    # categories recomputed at each operating point (secondary view)
    cats = []
    for m in ERROR_MODELS:
        for prot in ("majority", "published"):
            for t in EXT_TARGETS:
                e = ops[m, prot, t]["events"]
                c = categorise(e)
                for length, lm in (("short", e.duration_s < SHORT_S), ("long", e.duration_s >= SHORT_S)):
                    for k, n in c[lm & (c != "detected")].value_counts().items():
                        cats.append({"model": m, "protocol": prot, "fa_target": t, "length": length, "category": k, "n": int(n)})
    pd.DataFrame(cats).to_csv(EXT_OUT / "missed_categories_by_operating_point.csv", index=False)
    ok = overall[(overall.fa_per_h < FA_LIMIT) & (overall.fa_per_h_cf < FA_LIMIT)]
    best = []
    for prot in ("majority", "published"):
        for metric in ("sensitivity", "sensitivity_short", "timely", "timely_short", "seizure_burden_available"):
            top = ok[ok.protocol == prot].sort_values(metric, ascending=False).head(3)
            for rank, r in enumerate(top.itertuples(), 1):
                best.append({"protocol": prot, "metric": metric, "rank": rank, "model": r.model, "fa_target": r.fa_target,
                             "value": getattr(r, metric), "ci_low": getattr(r, f"{metric}_ci_low") if metric != "seizure_burden_available" else r.burden_available_ci_low,
                             "ci_high": getattr(r, f"{metric}_ci_high") if metric != "seizure_burden_available" else r.burden_available_ci_high,
                             "fa_per_h": r.fa_per_h, "fa_per_h_cf": r.fa_per_h_cf, "label": "EXPLORATORY model selection"})
    pd.DataFrame(best).to_csv(EXT_OUT / "best_below_2fa.csv", index=False)
    (EXT_OUT / "manifest.json").write_text(json.dumps({"git_head": git_head(), "targets": EXT_TARGETS, "fa_limit": FA_LIMIT,
                                                       "minutes": round((time.time() - t0) / 60, 1), "label": EXT_LABEL}, indent=2))
    print(f"extended done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="final evaluation of the frozen models")
    parser.add_argument("--extended", action="store_true", help="EXPLORATORY additional operating points")
    if parser.parse_args().extended:
        run_extended()
    else:
        run()
