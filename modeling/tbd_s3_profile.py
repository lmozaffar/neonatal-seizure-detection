"""Full performance profile of T-BD-S3 against T-BD, T-B and LGBM-TB (saved predictions; no training).

    .venv/bin/python -m modeling.tbd_s3_profile

EXPLORATORY, post hoc. T-BD-S3 is T-BD's classifier and saved predictions with smoothing fixed at 3 windows; the
question came from results on this dataset, so nothing here is independent validation. T-BD remains the frozen
primary model.

Selection: cross-fitted, as everywhere else (per held-out fold, the other four folds choose postprocessing and
threshold; light_smoothing.select restricted to smoothing 3, from the saved fold_curves_T-BD.parquet). It is not
strictly nested: the folds that choose a fold's threshold also train the classifier that scores it, and the
postprocessing grid and the S3 restriction were themselves chosen after seeing pooled results.
Other models use their saved selections (results/operating_points/selected.csv).

window_metrics   raw window scores; causal 3-window mean; causal mean over each model's own smoothing per fold at its
                 majority 1 FA/h selection. Pooled and mean-of-folds AUROC/AUPRC on eligible windows (training labels),
                 and per-second AUC under the published reference (as final_evaluation.published_style).
operating_points actual cross-fitted points, majority and published (lenient FD/h, agreed hours), 0.5-1.75.
s3_vs_tbd_actual paired patient-bootstrap differences at the actual points.
matched_fa       retrospective comparisons at matched held-out FA/h (not a selection).
verification     prediction hashes, selection reproduction, saved counts, held-out-blind selection, truncation causality.
selected.csv     every selection; the monitor reads T-BD-S3's majority 1 FA/h rows.
alarms_T-BD-S3_majority_1.parquet  T-BD-S3's held-out alarms at that point, the reference for monitor.verify.
Bootstrap: 2,000 paired patient resamples, seed 0, all 79 patients.
"""
from __future__ import annotations

import hashlib
import json
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import average_precision_score, roc_auc_score

from modeling import short_fusion as sf
from modeling.common import RESULTS_DIR
from modeling.dual_threshold import N_BOOT, SEED
from modeling.events import COUNT_COLUMNS, load_all_annotations, postprocess_grid, smooth_scores
from modeling.final_evaluation import SHORT_S, ext_selection, git_head, op_row, operating_point, paired_delta
from modeling.light_smoothing import ACTUAL, MATCHED, actual_rows, gate_rows, matched_rows, select, sweep
from modeling.phase1_froc import protocol_timelines
from modeling.phase1_summary import md_table
from modeling.protocols import MAJORITY, PROTOCOLS, PUBLISHED
from modeling.tb_vs_tbd import predictions

OUT = RESULTS_DIR / "tbd_s3_profile"
MODELS = ("T-BD", "T-BD-S3", "T-B", "LGBM-TB")
TARGETS = (0.5, 1.0, 1.5, 1.75)
COLORS = {"T-BD": "#d62728", "T-BD-S3": "#1f77b4", "T-B": "#eda100", "LGBM-TB": "#1baf7a"}
TBD_PREDICTIONS = RESULTS_DIR / "temporal_c1" / "predictions" / "predictions_T-BD.parquet"
MONITOR_ALARMS = OUT / "alarms_T-BD-S3_majority_1.parquet"


def base(model: str) -> str:
    return "T-BD" if model == "T-BD-S3" else model


def selections(curves: dict) -> dict:
    out = {}
    for name in ("majority", "published"):
        protocol = PROTOCOLS[name]
        for t in TARGETS:
            out["T-BD-S3", name, t] = select(curves[name], postprocess_grid(smoothing=(3,)), t, protocol)
            for m in ("T-BD", "T-B", "LGBM-TB"):
                out[m, name, t] = ext_selection(m, protocol, t)
    return out


def window_rows(model: str, scores: str, p: pd.DataFrame, annotations) -> list:
    keep = p.eligible.astype(bool) & p.label.isin([0, 1])
    folds = sf.window_metrics(p)
    rows = [{"model": model, "scores": scores, "kind": "window", "fold": str(r.fold), "auroc": r.auroc, "auprc": r.auprc}
            for r in folds.itertuples()]
    rows.append({"model": model, "scores": scores, "kind": "window", "fold": "mean of folds",
                 "auroc": folds.auroc.mean(), "auprc": folds.auprc.mean()})
    rows.append({"model": model, "scores": scores, "kind": "window", "fold": "pooled",
                 "auroc": roc_auc_score(p.label[keep], p.score[keep]), "auprc": average_precision_score(p.label[keep], p.score[keep])})
    # per-second AUC under the published reference, as final_evaluation.published_style
    tl = protocol_timelines(p, annotations, PUBLISHED, {1})[0][1]
    pos = tl.event >= 0
    k = tl.evaluable & (pos | ~tl.ambiguous)
    y, s, sid = pos[k], tl.score[k], tl.subject_id[k]
    per = [roc_auc_score(y[sid == i], s[sid == i]) for i in np.unique(sid) if y[sid == i].any() and (~y[sid == i]).any()]
    rows.append({"model": model, "scores": scores, "kind": "per-second, published", "fold": "pooled",
                 "auroc": roc_auc_score(y, s), "median_patient": float(np.median(per)), "q25": float(np.percentile(per, 25)),
                 "q75": float(np.percentile(per, 75)), "n_patients": len(per)})
    return rows


def own_smoothing(p: pd.DataFrame, assign: dict) -> pd.DataFrame:
    return pd.concat([q[q.fold == f] for f, (cfg, _) in assign.items() for q in [smooth_scores(p, cfg.smooth)]])


def heldout_blind(curves: pd.DataFrame, target: float, protocol) -> bool:
    """Scrambling a held-out fold's own sweep rows must not change that fold's selection."""
    configs = postprocess_grid(smoothing=(3,))
    chosen = select(curves, configs, target, protocol)
    rng = np.random.default_rng(SEED)
    for f in chosen:
        c = curves.copy()
        rows = (c.fold == f).to_numpy()
        c.loc[rows, COUNT_COLUMNS] = rng.permutation(c.loc[rows, COUNT_COLUMNS].to_numpy())
        if select(c, configs, target, protocol)[f] != chosen[f]:
            return False
    return True


def truncation(pred: pd.DataFrame, annotations, assign: dict, subjects) -> dict:
    """Cut every recording at a random 30-70% point: smoothed scores and alarms decided before the cut must not change."""
    rng = np.random.default_rng(SEED)
    end = pred.groupby("subject_id").end_s.max()
    cut = end * rng.uniform(0.3, 0.7, len(end))
    short = pred[pred.end_s <= pred.subject_id.map(cut)]
    k = max(c.smooth for c, _ in assign.values())
    a, b = (smooth_scores(q, k).set_index(["subject_id", "start_s"]).score for q in (pred, short))
    before = lambda al: set(al.loc[al.alarm_s <= al.subject_id.map(cut), ["subject_id", "start_s", "alarm_s"]].itertuples(index=False, name=None))
    full = before(operating_point(pred, annotations, MAJORITY, assign, subjects)["alarms"])
    trunc = before(operating_point(short, annotations, MAJORITY, assign, subjects)["alarms"])
    return {"scores_unchanged": np.array_equal(a.loc[b.index].to_numpy(), b.to_numpy(), equal_nan=True),
            "alarms_before_cut": len(full), "alarms_unchanged": full == trunc}


def profile(name: str, assigns: dict, saved: pd.DataFrame) -> dict:
    protocol = PROTOCOLS[name]
    preds = {m: predictions(m) for m in MODELS if m != "T-BD-S3"}
    annotations = load_all_annotations(preds["T-BD"].subject_id.unique())
    subjects = np.sort(preds["T-BD"].subject_id.unique())
    tables = {k: [] for k in ("gate", "operating_points", "s3_vs_tbd_actual", "per_fold", "matched_fa", "froc")}
    tables["monitor_alarms"] = None
    for target in TARGETS:
        t0, res = time.time(), {}
        for m in MODELS:
            assign = assigns[m, name, target]
            p = preds[base(m)]
            key = {"model": m, "protocol": name, "fa_target": target}
            op = operating_point(p, annotations, protocol, assign, subjects)
            tls, events = protocol_timelines(p, annotations, protocol, {c.smooth for c, _ in assign.values()})
            standard, timely = sweep(tls, events, assign, protocol, subjects)
            res[m] = {**op, "curves": {"standard": standard, "timely": timely}}
            if (m, name, target) == ("T-BD-S3", "majority", 1.0):
                tables["monitor_alarms"] = op["alarms"]
            tables["gate"] += gate_rows(key, op, res[m]["curves"], saved)
            ev, al = op["events"], op["alarms"]
            d, row = al.end_s - al.start_s, op_row(key, op, subjects)
            tables["operating_points"].append({
                **row, "timely_long": ev.timely[ev.duration_s >= SHORT_S].mean(), "meets_target": row["fa_per_h"] <= target,
                "n_alarms": len(al),
                "alarm_s_median": d.median(), "alarm_s_q25": d.quantile(0.25), "alarm_s_q75": d.quantile(0.75),
                "mean_smooth": np.mean([c.smooth for c, _ in assign.values()]), "label": ACTUAL})
            with np.errstate(invalid="ignore", divide="ignore"):
                tables["froc"].append(pd.DataFrame({
                    **key, "step": standard.steps, "fa_per_h": standard.false_alarms.sum(1) / standard.hours.sum(),
                    "sensitivity": standard.detected.sum(1) / standard.n_events.sum(),
                    "timely": timely.detected.sum(1) / timely.n_events.sum()}))
        if not all(g["passed"] for g in tables["gate"]):
            return tables
        key = {"arm": "T-BD-S3", "reference": "T-BD", "protocol": name, "fa_target": target}
        diffs, folds, influence = actual_rows(key, res["T-BD-S3"], res["T-BD"], subjects)
        a, r = res["T-BD-S3"], res["T-BD"]
        diffs[0]["d_timely_long"], diffs[0]["d_timely_long_ci_low"], diffs[0]["d_timely_long_ci_high"] = paired_delta(
            r["events"], a["events"], subjects, "timely", lambda e: e.duration_s >= SHORT_S)
        tables["s3_vs_tbd_actual"] += [{**row, **{k: influence[k] for k in ("folds_ahead", "folds_behind", "top_patient_share")}}
                                       for row in diffs]
        tables["per_fold"] += folds
        for ref in res:
            if ref != "T-BD-S3":
                tables["matched_fa"] += matched_rows({**key, "reference": ref}, res["T-BD-S3"], res[ref], target, subjects)
        print(f"{name} {target:g}: {time.time() - t0:.0f} s", flush=True)
    return tables


def figures(froc: pd.DataFrame, ops: pd.DataFrame) -> None:
    (OUT / "figures").mkdir(exist_ok=True)
    for prot in ("majority", "published"):
        fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
        for ax, measure in zip(axes, ("sensitivity", "timely")):
            for m in MODELS:
                c = froc[(froc.model == m) & (froc.protocol == prot) & (froc.fa_target == 1.0)].sort_values("step", ascending=False)
                c = c.iloc[:np.nanargmax(c.fa_per_h.to_numpy()) + 1]
                ax.plot(c.fa_per_h, c[measure], color=COLORS[m], lw=1.2, alpha=0.6)
                p = ops[(ops.model == m) & (ops.protocol == prot)].sort_values("fa_target")
                ax.plot(p.fa_per_h, p[measure], "o", color=COLORS[m], ms=5, label=m)
            ax.set_xscale("log"); ax.set_xlim(0.1, 4); ax.set_ylim(0, 1); ax.grid(alpha=0.3)
            ax.set_xticks([0.1, 0.25, 0.5, 1, 1.5, 2, 3], ["0.1", "0.25", "0.5", "1", "1.5", "2", "3"]); ax.minorticks_off()
            ax.set_xlabel(f"Actual {'false alarms' if prot == 'majority' else 'false detections'} per hour (held out)")
            ax.set_title(f"{'Standard' if measure == 'sensitivity' else 'Timely'} event sensitivity", fontsize=9)
        axes[0].set_ylabel("Sensitivity"); axes[1].legend(fontsize=8, loc="lower right")
        fig.suptitle(f"POST HOC, EXPLORATORY. {prot} reference. Lines: threshold sweep of each 1 FA/h selection "
                     "(retrospective); points: actual cross-fitted selections at 0.5-1.75", fontsize=9)
        fig.tight_layout(); fig.savefig(OUT / "figures" / f"froc_{prot}.png", dpi=150); plt.close(fig)


def run() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    curves = pd.read_parquet(RESULTS_DIR / "operating_points" / "fold_curves_T-BD.parquet")
    curves = {n: c.drop(columns="protocol") for n, c in curves.groupby("protocol")}
    assigns = selections(curves)
    check = []
    for name in ("majority", "published"):
        for t in TARGETS:
            full, saved = select(curves[name], postprocess_grid(), t, PROTOCOLS[name]), ext_selection("T-BD", PROTOCOLS[name], t)
            check.append({"check": f"full-grid rule reproduces saved T-BD selection, {name} {t:g}",
                          "passed": all(full[f][0] == saved[f][0] and np.isclose(full[f][1], saved[f][1], rtol=0) for f in saved)})
            check.append({"check": f"held-out fold blind (scrambled own rows), T-BD-S3 {name} {t:g}",
                          "passed": heldout_blind(curves[name], t, PROTOCOLS[name])})
    ls = pd.read_csv(RESULTS_DIR / "light_smoothing" / "selected.csv").query("model == 'T-BD-S3'")
    for t in (0.5, 1.0):
        prev = ls[np.isclose(ls.fa_target, t)].set_index("fold")
        here = assigns["T-BD-S3", "majority", t]
        check.append({"check": f"T-BD-S3 majority {t:g} selection equals light_smoothing",
                      "passed": all(here[f][0].name == prev.config[f] and here[f][1] == prev.threshold[f] for f in here)})
    sha = hashlib.sha256(TBD_PREDICTIONS.read_bytes()).hexdigest()
    frozen = json.loads((RESULTS_DIR / "final_evaluation" / "manifest.json").read_text())["inputs_sha256"]
    check.append({"check": "T-BD and T-BD-S3 predictions are the frozen T-BD file (sha256 as final_evaluation)",
                  "passed": sha == frozen["results/temporal_c1/predictions/predictions_T-BD.parquet"], "value": sha})

    preds = {m: predictions(m) for m in MODELS if m != "T-BD-S3"}
    check.append({"check": "T-BD-S3 raw scores identical to T-BD (same frame, compared to the frozen file)",
                  "passed": preds["T-BD"].score.equals(pd.read_parquet(TBD_PREDICTIONS).score)})
    annotations = load_all_annotations(preds["T-BD"].subject_id.unique())
    subjects = np.sort(preds["T-BD"].subject_id.unique())
    for m in ("T-BD", "T-BD-S3"):
        tr = truncation(preds["T-BD"], annotations, assigns[m, "majority", 1.0], subjects)
        check.append({"check": f"truncation: smoothed scores before the cut unchanged, {m}", "passed": tr["scores_unchanged"]})
        check.append({"check": f"truncation: alarms decided before the cut unchanged, {m}", "passed": tr["alarms_unchanged"],
                      "value": tr["alarms_before_cut"]})
    print(f"selections and checks {time.time() - t0:.0f} s", flush=True)
    if not all(c["passed"] for c in check):
        pd.DataFrame(check).to_csv(OUT / "verification.csv", index=False)
        raise SystemExit("verification failed; only verification.csv written")

    window = []
    for m in MODELS:
        p = preds[base(m)]
        if m != "T-BD-S3":
            window += window_rows(m, "raw", p, annotations)
            window += window_rows(m, "causal 3-window", smooth_scores(p, 3), annotations)
        window += window_rows(m, "causal, own 1 FA/h smoothing", own_smoothing(p, assigns[m, "majority", 1.0]), annotations)
    window = pd.DataFrame(window)
    pub = pd.read_csv(RESULTS_DIR / "final_evaluation" / "tables" / "published_style.csv").query("scores == 'raw causal' and model in @MODELS")
    for r in pub.itertuples():
        w = window[(window.model == r.model) & (window.scores == "raw") & (window.kind == "per-second, published")].iloc[0]
        check.append({"check": f"per-second published AUC reproduces E24, {r.model}",
                      "passed": np.isclose(w.auroc, r.pooled) and np.isclose(w.median_patient, r.median_patient)})
    window.to_csv(OUT / "window_metrics.csv", index=False)
    print(f"window metrics {time.time() - t0:.0f} s", flush=True)

    saved = pd.concat([
        pd.read_csv(RESULTS_DIR / "final_evaluation" / "extended" / "operating_points.csv"),
        pd.read_csv(RESULTS_DIR / "light_smoothing" / "operating_points.csv").query("model == 'T-BD-S3'")], ignore_index=True)
    jobs = Parallel(n_jobs=2)(delayed(profile)(n, assigns, saved) for n in ("majority", "published"))
    monitor_alarms = jobs[0].pop("monitor_alarms")
    jobs[1].pop("monitor_alarms")
    tables = {k: sum((j[k] for j in jobs), []) for k in jobs[0]}
    gate = pd.DataFrame(tables["gate"])
    check.append({"check": f"operating points reproduce saved counts and sweep step 0 ({len(gate)} checks)",
                  "passed": bool(gate.passed.all())})
    pd.DataFrame(check).to_csv(OUT / "verification.csv", index=False)
    gate.to_csv(OUT / "gate.csv", index=False)
    if not gate.passed.all():
        raise SystemExit("gate failed; only verification.csv and gate.csv written")

    pd.DataFrame([{"model": m, "protocol": n, "fa_target": t, "fold": f, "smooth": c.smooth, "min_duration_s": c.min_duration_s,
                   "merge_gap_s": c.merge_gap_s, "threshold": thr} for (m, n, t), a in assigns.items() for f, (c, thr) in a.items()]
                 ).to_csv(OUT / "selected.csv", index=False)
    for k in ("operating_points", "s3_vs_tbd_actual", "per_fold", "matched_fa"):
        pd.DataFrame(tables[k]).to_csv(OUT / f"{k}.csv", index=False)
    monitor_alarms[["subject_id", "start_s", "end_s", "alarm_s"]].to_parquet(MONITOR_ALARMS, index=False)
    froc, ops = pd.concat(tables["froc"], ignore_index=True), pd.DataFrame(tables["operating_points"])
    froc.to_csv(OUT / "froc.csv", index=False)
    figures(froc, ops)
    summary(window, ops, pd.DataFrame(tables["s3_vs_tbd_actual"]), pd.DataFrame(tables["matched_fa"]), pd.DataFrame(check))
    (OUT / "manifest.json").write_text(json.dumps({
        "git_head": git_head(), "minutes": round((time.time() - t0) / 60, 1), "tbd_predictions_sha256": sha,
        "read_from_saved": ["fold_curves_T-BD.parquet (T-BD-S3 selection)", "saved selections of T-BD, T-B, LGBM-TB"],
        "re_evaluated": "every operating point, from its saved selection, gated on the saved counts",
        "n_boot": N_BOOT, "seed": SEED}, indent=2))
    print(f"done in {(time.time() - t0) / 60:.1f} min")


def summary(window, ops, actual, matched, check) -> None:
    pct = lambda d, cols: d.assign(**{c: (100 * d[c]).round(1) for c in cols})
    w = window.query("fold in ['pooled', 'mean of folds']").pivot_table(
        index=["model", "scores"], columns=["kind", "fold"], values="auroc").round(3)
    w.columns = [f"AUROC {k} {f}" for k, f in w.columns]
    aup = window.query("kind == 'window' and fold in ['pooled', 'mean of folds']").pivot_table(
        index=["model", "scores"], columns="fold", values="auprc").round(3).add_prefix("AUPRC window ")
    med = window.query("kind == 'per-second, published'").set_index(["model", "scores"]).median_patient.round(3).rename("median patient AUC, published")
    w = w.join(aup).join(med).reset_index()
    cols = ["sensitivity", "sensitivity_short", "sensitivity_long", "timely", "timely_short", "timely_long"]
    o = pct(ops, cols + ["seizure_burden_annotated", "seizure_burden_available"])
    o = o[["protocol", "fa_target", "model", "fa_per_h", "meets_target", "n_detected", "n_events", *cols, "latency_median_s",
           "latency_q25_s", "latency_q75_s", "seizure_burden_annotated", "seizure_burden_available", "alarm_s_median",
           "alarm_burden_s_per_h", "patients_with_events_none_detected", "patients_no_fa", "patients_fa_gt1", "mean_smooth"]].round(3)
    ci = lambda d, k: d.apply(lambda r: f"{100 * r[k]:+.1f} ({100 * r[k + '_ci_low']:+.1f}, {100 * r[k + '_ci_high']:+.1f})", axis=1)
    a = actual[actual.exclusion == "all patients"]
    a = a[["protocol", "fa_target"]].assign(**{k: ci(a, f"d_{k}") for k in ("sensitivity", "short", "long", "timely",
                                                                             "timely_short", "timely_long")},
                                            fa_per_h=a.fa_per_h_arm.round(3).astype(str) + " vs " + a.fa_per_h_ref.round(3).astype(str),
                                            latency=a.d_latency_median_s.astype(str) + " s")
    mt = matched[(matched.exclusion == "all patients") & (matched.fa_point != "lowest_realised")]
    mt = mt.pivot_table(index=["protocol", "fa_target", "reference"], columns="measure", values=["d_sensitivity", "d_short"])
    mt.columns = [f"{v} {m}" for v, m in mt.columns]
    lines = ["# T-BD-S3 performance profile", "",
             "**POST HOC, EXPLORATORY.** Cross-fitted selection (not strictly nested); internal evidence only, not independent "
             "validation. T-BD remains the frozen primary model.", "",
             "## Verification", "", md_table(check[["check", "passed"]]), "",
             "## Window-level and per-second discrimination (threshold-free)", "",
             "Raw = window scores; causal 3-window and own-smoothing = past-only means; published = per-second AUC under the "
             "published reference.", "", md_table(w), "",
             f"## Actual cross-fitted operating points ({ACTUAL})", "", md_table(o), "",
             "## T-BD-S3 - T-BD at the actual points (points, 95% paired patient-bootstrap CI)", "", md_table(a), "",
             f"## Retrospective matched-rate differences, T-BD-S3 - reference (points) ({MATCHED})", "",
             md_table((100 * mt).round(1).reset_index())]
    (OUT / "summary.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    run()
