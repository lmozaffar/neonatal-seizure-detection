"""Direction 1, Part A: T-B vs T-BD on existing held-out predictions, with criteria frozen before any result.

    .venv/bin/python -m modeling.tb_vs_tbd

RETROSPECTIVE. T-B was a descriptive ablation in E14 and is compared here only because its held-out results looked
better. Every number comes from the same 79 patients that suggested the comparison, with patient-cross-fitted (not
strictly nested) thresholds. A favourable result is "internally supported", never independent confirmation.

Frozen before running (FROZEN below; committed to git before the first run):
  Primary    majority reference, 1 FA/h selections, matched FA/h at the lower of the two realised rates:
             T-B - T-BD overall event sensitivity >= +2 points and its 95% paired patient-bootstrap lower bound > 0;
             short (< 60 s) lower bound >= -2 points; T-B's realised FA/h at its own selection <= 1.10.
  Robustness (Part A) point estimate of the primary difference > 0 without patient 16, without 41, without both
             (evaluation-only exclusion, selections unchanged); T-B detects more than T-BD in >= 3 of 5 folds at
             their own 1 FA/h selections; the top patient holds < 40% of the net gain.
  Deferred   (Part B, not run) sign agreement in >= 4 of 5 subsample seeds; strictly nested evaluation keeps the sign.
  Descriptive everything else: published reference, 0.5 FA/h, FA/h points 1, 0.75, 0.5, duration bins, expert
             agreement, the 2 x 2 block design (C1, T-B, T-D, T-BD) and window AUROC.

This module also holds the evaluation core shared by the later experiments: the saved predictions and selections of
every model (predictions, selection), held-out tables (short_fusion.timeline_tables), matched-FA curves over E14's
81 threshold steps, and the paired patient bootstrap (2,000 resamples, NumPy seed 0, all 79 patients).

Outputs in results/tb_vs_tbd/: frozen_criteria.json, operating_points.csv, comparison.csv, matched_fa.csv,
per_fold.csv, per_patient.csv, influence.csv, duration_bins.csv, block_design.csv, verdict.json, summary.md
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from modeling import short_fusion as sf
from modeling.common import RESULTS_DIR
from modeling.dual_threshold import N_BOOT, SEED
from modeling.events import FA_TARGETS, PostProcessing, load_all_annotations
from modeling.phase1_froc import load_assignments, protocol_timelines
from modeling.phase2_evaluate import comparison_row
from modeling.protocols import MAJORITY, PUBLISHED, Protocol
from modeling.temporal_c1 import MATCH_STEPS, restrict_curve

OUT_DIR = RESULTS_DIR / "tb_vs_tbd"
LABEL = ("RETROSPECTIVE, post hoc comparison on the patients that suggested it; patient-cross-fitted, not strictly "
         "nested; not independent confirmation")
PROTOCOL_LIST = (MAJORITY, PUBLISHED)
FA_POINTS = (1.0, 0.75, 0.5)
EXCLUSIONS = {"all patients": (), "without 16": (16,), "without 41": (41,), "without 16 and 41": (16, 41)}
DURATION_EDGES = (0, 30, 60, 120, 180, np.inf)
DURATION_LABELS = ("<30 s", "30-60 s", "60-120 s", "120-180 s", "180+ s")
PREDICTIONS = {"A0": "predictions_SVC_set2.parquet", "C1": "phase2/predictions/predictions_C1_phase2.parquet",
               "T-B": "temporal_c1/predictions/predictions_T-B.parquet",
               "T-D": "temporal_c1/predictions/predictions_T-D.parquet",
               "T-BD": "temporal_c1/predictions/predictions_T-BD.parquet",
               "LGBM-TB": "lgbm_channels/predictions/predictions_LGBM-TB.parquet",
               "LightGBM": "predictions_LightGBM_set2.parquet"}
# model: (selection directory, model name and feature set in its selected.csv); T-B, T-D and T-BD are in temporal_c1
SELECTIONS = {"A0": ("phase1/froc", "SVC", "set2"), "C1": ("phase2/froc", "C1", "phase2"),
              "LGBM-TB": ("lgbm_channels/froc", "LGBM-TB", "channels"), "LightGBM": ("lgbm_channels/froc", "LightGBM", "set2")}

FROZEN = {
    "comparison": "T-B minus T-BD",
    "primary": {"protocol": "majority", "fa_target": 1.0, "fa_point": "lowest_realised",
                "min_d_sensitivity": 0.02, "d_sensitivity_ci_low_above": 0.0,
                "min_d_sensitivity_short_ci_low": -0.02, "max_realised_fa_per_h": 1.10},
    "robustness": {"exclusions_point_estimate_above": 0.0, "exclusions": ["without 16", "without 41", "without 16 and 41"],
                   "min_folds_ahead": 3, "max_top_patient_share": 0.40},
    "deferred": {"seed_sign_agreement": "4 of 5 seeds", "nested_keeps_sign": True},
    "n_boot": N_BOOT, "seed": SEED, "match_steps": [min(MATCH_STEPS), max(MATCH_STEPS)],
}


def predictions(model: str) -> pd.DataFrame:
    return pd.read_parquet(RESULTS_DIR / PREDICTIONS[model])


def selection(model: str, protocol: Protocol, target: float) -> dict:
    """{fold: (postprocessing, threshold)} of the model's saved cross-fitted selection for its own protocol."""
    if model in SELECTIONS:
        froc_dir, name, feature_set = SELECTIONS[model]
        return load_assignments(RESULTS_DIR / froc_dir, name, feature_set, protocol.name, target)["postprocessed"]
    sel = pd.read_csv(RESULTS_DIR / "temporal_c1" / "selected.csv")
    sel = sel[(sel.run == model) & (sel.method == "postprocessed") & (sel.protocol == protocol.name)
              & np.isclose(sel.fa_target, target)]
    if len(sel) != 5:
        raise SystemExit(f"{model}: expected 5 folds in temporal_c1/selected.csv, found {len(sel)}")
    return {int(r.fold): (PostProcessing(int(r.smooth), int(r.min_duration_s), int(r.merge_gap_s)), float(r.threshold))
            for r in sel.itertuples()}


def agreement(ev: pd.DataFrame, annotations: dict) -> pd.Series:
    """Share of each event's seconds marked by all three experts, binned."""
    def frac(r):
        a = annotations[int(r.subject_id)][:, int(r.start_s):int(r.end_s)]
        return float(((np.nan_to_num(a) == 1).sum(0) == 3).mean())
    f = ev.apply(frac, axis=1)
    return pd.cut(f, [-0.01, 0.0, 0.5, 1.0], labels=["2 of 3 only", "partly all 3 (<=50%)", "mostly all 3 (>50%)"])


def bootstrap(ref_pat: pd.DataFrame, arm_pat: pd.DataFrame, exclude=()) -> dict:
    """95% paired patient-bootstrap intervals of arm - reference (the resampling of dual_threshold.paired_bootstrap)."""
    r = ref_pat[~ref_pat.subject_id.isin(exclude)].sort_values("subject_id").reset_index(drop=True)
    d = arm_pat.set_index("subject_id").loc[r.subject_id].reset_index()
    idx = np.random.default_rng(SEED).integers(0, len(r), size=(N_BOOT, len(r)))

    def ratio(t, num, den):
        return t[num].to_numpy(float)[idx].sum(1) / t[den].to_numpy(float)[idx].sum(1)

    out = {}
    with np.errstate(invalid="ignore", divide="ignore"):
        for key, num, den in [("d_sensitivity", "n_detected", "n_events"),
                              ("d_sensitivity_short", "n_detected_short", "n_events_short"),
                              ("d_sensitivity_long", "n_detected_long", "n_events_long"),
                              ("d_fa_per_h", "n_false_alarms_protocol", "hours_protocol")]:
            lo, hi = np.nanpercentile(ratio(d, num, den) - ratio(r, num, den), [2.5, 97.5])
            out[f"{key}_ci_low"], out[f"{key}_ci_high"] = float(lo), float(hi)
    return out


def arm_tables(pred: pd.DataFrame, annotations: dict, protocol: Protocol, assign: dict, subjects: np.ndarray) -> dict:
    """Held-out tables at the selection, plus the threshold-step curve; long-seizure counts added to the table."""
    timelines, events = protocol_timelines(pred, annotations, protocol, {c.smooth for c, _ in assign.values()})
    t = sf.timeline_tables(timelines, events, assign, protocol)
    t["table"] = t["table"].assign(n_events_long=lambda d: d.n_events - d.n_events_short,
                                   n_detected_long=lambda d: d.n_detected - d.n_detected_short)
    t["curve"] = sf.scored_curve(timelines, events, assign, sf.reference_grid(timelines, assign), protocol,
                                 MATCH_STEPS, subjects)
    t["events"] = t["events"].assign(end_s=lambda e: e.start_s + e.duration_s)
    t["assignment"] = assign
    return t


def _pooled(curve: sf.Curve, ix) -> dict:
    with np.errstate(invalid="ignore", divide="ignore"):
        det, short = curve.detected[:, ix].sum(1), curve.detected_short[:, ix].sum(1)
        n, n_short = curve.n_events[ix].sum(), curve.n_short[ix].sum()
        return {"fa": curve.false_alarms[:, ix].sum(1) / curve.hours[ix].sum(), "sensitivity": det / n,
                "short": short / n_short, "long": (det - short) / (n - n_short)}


def matched(arm: sf.Curve, ref: sf.Curve, fa_points=FA_POINTS, n_boot: int = N_BOOT, seed: int = SEED) -> list[dict]:
    """Arm - reference sensitivity (all, short, long) at matched FA/h, interpolated inside every paired resample."""
    n = arm.detected.shape[1]
    idx = sf.bootstrap_indices(n, n_boot, seed)
    step0 = lambda c, p: float(p["fa"][np.flatnonzero(c.steps == 0)[0]])

    def points(ix):
        a, r = _pooled(arm, ix), _pooled(ref, ix)
        lowest = min(step0(arm, a), step0(ref, r))
        out = {}
        for name, fa in (("lowest_realised", lowest), *((f"{p:g}", p) for p in fa_points)):
            out[name] = {"fa": fa, **{f"{k}_{side}": sf.interpolate_sensitivity(p["fa"], p[k], fa)
                                      for side, p in (("arm", a), ("ref", r)) for k in ("sensitivity", "short", "long")}}
        return out

    obs = points(np.arange(n))
    boots = [points(row) for row in idx]
    rows = []
    for name, o in obs.items():
        row = {"fa_point": name, "fa_value": o["fa"]}
        for k in ("sensitivity", "short", "long"):
            row[f"{k}_arm"], row[f"{k}_ref"] = o[f"{k}_arm"], o[f"{k}_ref"]
            v = np.array([b[name][f"{k}_arm"] - b[name][f"{k}_ref"] for b in boots])
            ok = np.isfinite(v)
            lo, hi = np.percentile(v[ok], [2.5, 97.5]) if ok.any() else (np.nan, np.nan)
            row.update({f"d_{k}": o[f"{k}_arm"] - o[f"{k}_ref"], f"d_{k}_ci_low": float(lo), f"d_{k}_ci_high": float(hi),
                        f"d_{k}_n_valid_boot": int(ok.sum())})
        rows.append(row)
    return rows


def restrict(t: dict, excluded) -> dict:
    keep = lambda d: d[~d.subject_id.isin(excluded)]
    return {"table": keep(t["table"]), "events": keep(t["events"]), "patients": keep(t["patients"])}


def pooled_row(t: dict) -> dict:
    s = t["table"].sum(numeric_only=True)
    return {"n_events": int(s.n_events), "sensitivity": s.n_detected / s.n_events,
            "sensitivity_short": s.n_detected_short / s.n_events_short,
            "sensitivity_long": s.n_detected_long / s.n_events_long,
            "fa_per_h": s.n_false_alarms_protocol / s.hours_protocol, "n_false_alarms": int(s.n_false_alarms_protocol)}


def compare_arms(arm_name: str, arm: dict, ref_name: str, ref: dict, protocol: str, target: float,
                 subjects: np.ndarray, annotations: dict) -> dict:
    """Every comparison table of one arm against one reference at one protocol and FA/h target."""
    key = {"arm": arm_name, "reference": ref_name, "protocol": protocol, "fa_target": target}
    out = {k: [] for k in ("comparison", "matched", "per_fold", "per_patient", "influence", "duration")}
    for label, excl in EXCLUSIONS.items():
        a, r = (restrict(arm, excl), restrict(ref, excl)) if excl else (arm, ref)
        pa, pr = pooled_row(a), pooled_row(r)
        ci = bootstrap(r["table"], a["table"])
        base = comparison_row(arm_name, ref_name, False, protocol, target,
                              {"pooled": {"sensitivity": pa["sensitivity"], "fa_per_h_protocol": pa["fa_per_h"],
                                          "latency_median_s": np.nan}, **a},
                              {"pooled": {"sensitivity": pr["sensitivity"], "fa_per_h_protocol": pr["fa_per_h"],
                                          "latency_median_s": np.nan}, **r}, N_BOOT)
        out["comparison"].append({**key, "exclusion": label, **{f"{k}_arm": v for k, v in pa.items()},
                                  **{f"{k}_ref": v for k, v in pr.items()},
                                  "d_sensitivity": pa["sensitivity"] - pr["sensitivity"],
                                  "d_sensitivity_short": pa["sensitivity_short"] - pr["sensitivity_short"],
                                  "d_sensitivity_long": pa["sensitivity_long"] - pr["sensitivity_long"],
                                  "d_fa_per_h": pa["fa_per_h"] - pr["fa_per_h"], **ci,
                                  "d_latency_median_both_s": base["d_latency_median_both_s"], "label": LABEL})
        ca = restrict_curve(arm["curve"], subjects, excl) if excl else arm["curve"]
        cr = restrict_curve(ref["curve"], subjects, excl) if excl else ref["curve"]
        out["matched"] += [{**key, "exclusion": label, **row, "label": LABEL} for row in matched(ca, cr)]

    ev = arm["events"].merge(ref["events"][["event_row", "detected"]], on="event_row", suffixes=("", "_ref"))
    for fold, g in ev.groupby("fold"):
        pa, pr = arm["patients"][arm["patients"].fold == fold], ref["patients"][ref["patients"].fold == fold]
        out["per_fold"].append({**key, "fold": int(fold), "n_events": len(g), "n_detected_arm": int(g.detected.sum()),
                                "n_detected_ref": int(g.detected_ref.sum()),
                                "fa_per_h_arm": pa.n_false_alarms_protocol.sum() / pa.hours_protocol.sum(),
                                "fa_per_h_ref": pr.n_false_alarms_protocol.sum() / pr.hours_protocol.sum()})
    gain = (ev.detected.astype(int) - ev.detected_ref.astype(int)).groupby(ev.subject_id).sum()
    fa = arm["patients"].set_index("subject_id").n_false_alarms_protocol - \
        ref["patients"].set_index("subject_id").n_false_alarms_protocol
    pp = pd.DataFrame({"d_detected": gain}).join(fa.rename("d_false_alarms"), how="outer").fillna(0)
    pp = pp.join(ev.groupby("subject_id").size().rename("n_events")).fillna({"n_events": 0})
    out["per_patient"] = [{**key, "subject_id": int(s), **r} for s, r in pp.iterrows()]
    net = int(gain.sum())
    nz = gain[gain != 0]
    sign = binomtest(int((nz > 0).sum()), len(nz)) if len(nz) else None
    out["influence"].append({**key, "net_detected": net, "n_patients_gain": int((gain > 0).sum()),
                             "n_patients_loss": int((gain < 0).sum()),
                             "sign_test_p": sign.pvalue if sign else np.nan,
                             "top_patient": int(gain.idxmax()) if net > 0 else None,
                             "top_patient_share": float(gain.max() / net) if net > 0 else np.nan,
                             "top3_share": float(gain.sort_values(ascending=False).head(3).sum() / net) if net > 0 else np.nan,
                             "min_d_sensitivity_leave_one_out": min(
                                 (ev[ev.subject_id != s].detected.mean() - ev[ev.subject_id != s].detected_ref.mean())
                                 for s in gain.index),
                             "label": LABEL})
    ag = agreement(ev.rename(columns={}), annotations).to_numpy()
    ev = ev.assign(duration_bin=pd.cut(ev.duration_s, DURATION_EDGES, right=False, labels=DURATION_LABELS), agreement=ag)
    for dim in ("duration_bin", "agreement"):
        for level, g in ev.groupby(dim, observed=True):
            out["duration"].append({**key, "dimension": dim, "level": str(level), "n_events": len(g),
                                    "n_detected_arm": int(g.detected.sum()), "n_detected_ref": int(g.detected_ref.sum()),
                                    "n_patients": g.subject_id.nunique()})
    return out


def verdict(frozen: dict, comparison: pd.DataFrame, matched_df: pd.DataFrame, per_fold: pd.DataFrame,
            influence: pd.DataFrame, arm: str, ref: str, label: str = LABEL) -> dict:
    p = frozen["primary"]
    sel = lambda d: d[(d.arm == arm) & (d.reference == ref) & (d.protocol == p["protocol"])
                      & np.isclose(d.fa_target, p["fa_target"])]
    m = sel(matched_df)
    m = m[m.fa_point == p["fa_point"]].set_index("exclusion")
    c = sel(comparison).set_index("exclusion")
    f = sel(per_fold)
    inf = sel(influence).iloc[0]
    prim = m.loc["all patients"]
    crit = {"d_sensitivity_at_least_min": bool(prim.d_sensitivity >= p["min_d_sensitivity"] - 1e-12),
            "d_sensitivity_ci_low_above_0": bool(prim.d_sensitivity_ci_low > p["d_sensitivity_ci_low_above"]),
            "realised_fa_within_limit": bool(c.loc["all patients"].fa_per_h_arm <= p["max_realised_fa_per_h"])}
    if "min_d_sensitivity_short_ci_low" in p:
        crit["short_ci_low_at_least_min"] = bool(prim.d_short_ci_low >= p["min_d_sensitivity_short_ci_low"])
    if "min_d_sensitivity_long_ci_low" in p:
        crit["long_ci_low_at_least_min"] = bool(prim.d_long_ci_low >= p["min_d_sensitivity_long_ci_low"])
    r = frozen["robustness"]
    rob = {f"positive_{e.replace(' ', '_')}": bool(m.loc[e].d_sensitivity > r["exclusions_point_estimate_above"])
           for e in r["exclusions"]}
    rob["folds_ahead_at_least_min"] = bool((f.n_detected_arm > f.n_detected_ref).sum() >= r["min_folds_ahead"])
    rob["top_patient_share_below_max"] = bool(not inf.top_patient_share >= r["max_top_patient_share"])
    return {"arm": arm, "reference": ref, "matched_fa_per_h": float(prim.fa_value),
            "d_sensitivity": float(prim.d_sensitivity), "ci": [float(prim.d_sensitivity_ci_low), float(prim.d_sensitivity_ci_high)],
            "d_short": float(prim.d_short), "d_short_ci": [float(prim.d_short_ci_low), float(prim.d_short_ci_high)],
            "d_long": float(prim.d_long), "d_long_ci": [float(prim.d_long_ci_low), float(prim.d_long_ci_high)],
            "realised_fa_per_h_arm": float(c.loc["all patients"].fa_per_h_arm),
            "folds_ahead": int((f.n_detected_arm > f.n_detected_ref).sum()), "top_patient_share": float(inf.top_patient_share),
            "primary_criteria": crit, "primary_met": all(crit.values()), "robustness_criteria": rob,
            "robustness_met": all(rob.values()), "deferred": frozen.get("deferred"),
            "interpretation": ("internally supported (retrospective, not confirmed)" if all(crit.values()) and all(rob.values())
                               else "not supported by the frozen criteria"), "label": label}


def md_table(df: pd.DataFrame) -> str:
    fmt = lambda v: (f"{v:.3f}" if isinstance(v, float) and np.isfinite(v) else ("" if isinstance(v, float) else str(v)))
    return "\n".join(["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)]
                     + ["| " + " | ".join(fmt(v) for v in r) + " |" for r in df.itertuples(index=False)])


def write_frozen(out_dir: Path, frozen: dict) -> str:
    text = json.dumps(frozen, indent=2, sort_keys=True)
    digest = hashlib.sha256(text.encode()).hexdigest()
    path = out_dir / "frozen_criteria.json"
    if path.exists() and json.loads(path.read_text()).get("sha256") != digest:
        raise SystemExit(f"{path} holds different criteria; the frozen criteria must not change after a run")
    path.write_text(json.dumps({"criteria": frozen, "sha256": digest}, indent=2))
    return digest


def run_comparisons(pairs, preds: dict, assigns: dict, annotations: dict, subjects: np.ndarray,
                    targets=FA_TARGETS, protocols=PROTOCOL_LIST) -> dict:
    """pairs: [(arm, reference)]; assigns[(model, protocol, target)] = {fold: (config, threshold)}."""
    tables = {k: [] for k in ("operating", "comparison", "matched", "per_fold", "per_patient", "influence", "duration")}
    models = sorted({m for p in pairs for m in p})
    for protocol in protocols:
        for target in targets:
            built = {m: arm_tables(preds[m], annotations, protocol, assigns[m, protocol.name, target], subjects)
                     for m in models}
            for m, t in built.items():
                tables["operating"].append({"model": m, "protocol": protocol.name, "fa_target": target,
                                            **pooled_row(t), "label": LABEL})
            for arm, ref in pairs:
                out = compare_arms(arm, built[arm], ref, built[ref], protocol.name, target, subjects, annotations)
                for k, v in out.items():
                    tables[k] += v
    return {k: pd.DataFrame(v) for k, v in tables.items()}


FILE_NAMES = {"operating": "operating_points", "matched": "matched_fa", "duration": "duration_bins"}


def write_tables(res: dict, out_dir: Path) -> None:
    for name, df in res.items():
        df.to_csv(out_dir / f"{FILE_NAMES.get(name, name)}.csv", index=False)


def block_design(preds: dict, annotations: dict) -> pd.DataFrame:
    """2 x 2 (B block, D block) over C1, T-B, T-D, T-BD: per fold detections and FA/h at own 1 FA/h selections,
    plus window AUROC per fold."""
    rows = []
    auroc = {m: sf.window_metrics(preds[m]).set_index("fold") for m in ("C1", "T-B", "T-D", "T-BD")}
    for protocol in PROTOCOL_LIST:
        for target in FA_TARGETS:
            for m, (b, d) in {"C1": (0, 0), "T-B": (1, 0), "T-D": (0, 1), "T-BD": (1, 1)}.items():
                timelines, events = protocol_timelines(preds[m], annotations, protocol, {1, 3, 5, 7})
                t = sf.timeline_tables(timelines, events, selection(m, protocol, target), protocol)
                for fold, g in t["events"].groupby("fold"):
                    p = t["patients"][t["patients"].fold == fold]
                    rows.append({"protocol": protocol.name, "fa_target": target, "model": m, "B": b, "D": d,
                                 "fold": int(fold), "n_events": len(g), "n_detected": int(g.detected.sum()),
                                 "fa_per_h": p.n_false_alarms_protocol.sum() / p.hours_protocol.sum(),
                                 "auroc": float(auroc[m].auroc[fold]), "auprc": float(auroc[m].auprc[fold])})
    return pd.DataFrame(rows)


def run(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    digest = write_frozen(out_dir, FROZEN)
    models = ("C1", "T-B", "T-D", "T-BD")
    preds = {m: predictions(m) for m in models}
    annotations = load_all_annotations(preds["T-BD"].subject_id.unique())
    subjects = np.sort(preds["T-BD"].subject_id.unique())
    assigns = {(m, p.name, t): selection(m, p, t) for m in models for p in PROTOCOL_LIST for t in FA_TARGETS}
    res = run_comparisons([("T-B", "T-BD")], preds, assigns, annotations, subjects)
    write_tables(res, out_dir)
    blocks = block_design(preds, annotations)
    blocks.to_csv(out_dir / "block_design.csv", index=False)
    v = verdict(FROZEN, res["comparison"], res["matched"], res["per_fold"], res["influence"], "T-B", "T-BD")
    v["frozen_sha256"] = digest
    (out_dir / "verdict.json").write_text(json.dumps(v, indent=2))

    m = res["matched"]
    lines = ["# T-B vs T-BD (Direction 1, Part A)", "", f"**{LABEL}.**", "", f"Frozen criteria sha256 `{digest}`.", "",
             "## Verdict", "", "```", json.dumps(v, indent=2), "```", "", "## Matched FA/h", ""]
    cols = ["protocol", "fa_target", "exclusion", "fa_point", "fa_value", "sensitivity_arm", "sensitivity_ref",
            "d_sensitivity", "d_sensitivity_ci_low", "d_sensitivity_ci_high", "d_short", "d_short_ci_low",
            "d_short_ci_high", "d_long", "d_long_ci_low", "d_long_ci_high"]
    lines += [md_table(m[cols]), "", "## Selected operating points", "",
              md_table(res["comparison"][["protocol", "fa_target", "exclusion", "sensitivity_arm", "sensitivity_ref",
                                          "sensitivity_short_arm", "sensitivity_short_ref", "sensitivity_long_arm",
                                          "sensitivity_long_ref", "fa_per_h_arm", "fa_per_h_ref", "d_sensitivity",
                                          "d_sensitivity_ci_low", "d_sensitivity_ci_high"]]), "",
              "## Per fold", "", md_table(res["per_fold"]), "", "## Influence", "", md_table(res["influence"]), "",
              "## Duration and agreement", "", md_table(res["duration"]), "", "## 2 x 2 block design", "",
              md_table(blocks)]
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n")
    print(json.dumps(v, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    run(parser.parse_args().out_dir)


if __name__ == "__main__":
    main()
