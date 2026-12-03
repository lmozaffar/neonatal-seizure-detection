"""Lighter smoothing for T-BD and T-B: restricted postprocessing selections on saved predictions (no training).

    .venv/bin/python -m modeling.light_smoothing

EXPLORATORY, post hoc. The question came from results on this dataset, so a pass is internal support only, never independent confirmation. T-BD remains the frozen primary model.

Arms per model (majority reference, 0.5 and 1 FA/h): Original = the saved selection (smoothing 1, 3, 5 or 7);
S1 = smoothing 1 only; S3 = smoothing 3 only; minimum duration and merge gap over the full grid in every arm.
Selection: phase1_froc.choose's postprocessed rule (per held-out fold, on the other four folds: highest sensitivity
under the FA/h target, ties to lower FA/h) on the restricted grid, from the saved threshold sweeps
results/operating_points/fold_curves_<model>.parquet.
Gate: the rule on the full grid must reproduce every saved Original selection, and each operating point the saved
E24 counts (gate_rows); otherwise only the gate files are written.

Criteria (FROZEN, written with their sha256 before anything runs). Primary: T-BD S1 - T-BD Original and
T-BD S3 - T-BD Original at 1 FA/h; the same rules are applied descriptively to T-B and to 0.5 FA/h. (The frozen
criteria also name a third model, U, from an experiment that is no longer part of this repository; it was dropped.)
  P1  timely short-seizure sensitivity, matched FA/h = target: difference >= +5 points, 95% CI lower bound > 0
  G1  overall sensitivity, matched FA/h = target: difference >= -2 points, 95% CI lower bound >= -5 points
  G2  actual FA/h at the restricted arm's own selection <= 1.10 x target (meets_target, FA/h <= target, is
      reported separately and is not a criterion)
  G3  patients above 1 FA/h at that selection <= Original's + 3
  R1  P1's difference > 0 without patient 16, without 41, without both
  R2  restricted timely short detections >= Original's in >= 4 of 5 folds (actual selections)
  R3  top patient < 40% of the net timely short gain (actual selections)
"Internally supported" = all seven. Multiplicity: P1 and G1 are also given with Bonferroni-adjusted (2 primary
comparisons, 97.5%) intervals on the same resamples, and supported_adjusted applies P1 and G1 to those.
Matched-rate rows are retrospective (held-out FA/h, not a selection); actual rows are the cross-fitted selections.
Bootstrap: 2,000 paired patient resamples, seed 0, all 79 patients.
"""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd

from modeling import short_fusion as sf
from modeling.common import RESULTS_DIR
from modeling.dual_threshold import N_BOOT, SEED
from modeling.events import lofo_choice, load_all_annotations, postprocess_grid
from modeling.final_evaluation import SHORT_S, ext_selection, git_head, op_row, operating_point, paired_delta
from modeling.phase1_froc import _rows_of, protocol_timelines
from modeling.protocols import MAJORITY, as_scan_counts
from modeling.phase1_summary import md_table
from modeling.tb_vs_tbd import EXCLUSIONS, _pooled, matched, predictions, write_frozen
from modeling.temporal_c1 import MATCH_STEPS, restrict_curve
from modeling.timing_baseline import alarms, match_layout

OUT = RESULTS_DIR / "light_smoothing"
MODELS = ("T-BD", "T-B")
ARMS = {"Original": (1, 3, 5, 7), "S1": (1,), "S3": (3,)}
TARGETS = (0.5, 1.0)
PRIMARY = ("T-BD-S1", "T-BD-S3")
LABEL = "EXPLORATORY, post hoc; internal support only, not independent confirmation"
ACTUAL = "POST HOC, EXPLORATORY: actual cross-fitted operating point"
MATCHED = "POST HOC, EXPLORATORY: retrospective matched-rate comparison (held-out FA/h; not a selection)"
FROZEN = {
    "primary": {"comparisons": ["T-BD-S1 - T-BD", "T-BD-S3 - T-BD"], "protocol": "majority", "fa_target": 1.0,
                "fa_point": "matched FA/h = target"},
    "P1_min_d_timely_short": 0.05, "P1_ci_low_above": 0.0,
    "G1_min_d_sensitivity": -0.02, "G1_min_ci_low": -0.05,
    "G2_max_fa_ratio": 1.10, "G3_max_extra_patients_fa_gt1": 3,
    "R1_exclusions": ["without 16", "without 41", "without 16 and 41"], "R2_min_folds_not_behind": 4,
    "R3_max_top_patient_share": 0.40,
    "adjusted": {"method": "Bonferroni over the 2 primary comparisons", "level": 0.975, "criteria": ["P1", "G1"]},
    "secondary": "same rules, descriptive: T-B and U arms, 0.5 FA/h, T-BD-S1 / T-BD-S3 vs U",
    "n_boot": N_BOOT, "seed": SEED,
}


def name(model: str, arm: str) -> str:
    return model if arm == "Original" else f"{model}-{arm}"


def select(fold_curves: pd.DataFrame, configs, target: float, protocol=MAJORITY) -> dict:
    """phase1_froc.choose's postprocessed rule; choose itself needs the unsmoothed baseline in the grid."""
    scan = as_scan_counts(fold_curves, protocol)
    choices = {c: lofo_choice(_rows_of(scan, c), target) for c in configs}
    folds = choices[configs[0]].index
    best = {f: min(configs, key=lambda c: (-choices[c].other_sensitivity[f], choices[c].other_fa_per_h[f], c)) for f in folds}
    return {int(f): (c, float(choices[c].threshold[f])) for f, c in best.items()}


def adjusted_ci(arm: dict, ref: dict, measure: str, k: str, fa: float) -> tuple[float, float]:
    """Bonferroni (2 comparisons) interval of arm - ref at matched FA/h, on tb_vs_tbd.matched's resamples."""
    ca, cr = arm["curves"][measure], ref["curves"][measure]
    d = []
    for ix in sf.bootstrap_indices(ca.detected.shape[1], N_BOOT, SEED):
        a, r = _pooled(ca, ix), _pooled(cr, ix)
        d.append(sf.interpolate_sensitivity(a["fa"], a[k], fa) - sf.interpolate_sensitivity(r["fa"], r[k], fa))
    lo, hi = np.nanpercentile(d, [1.25, 98.75])
    return float(lo), float(hi)


def timely_short_rows(key: dict, a: dict, r: dict) -> dict:
    ev = a["events"].merge(r["events"][["event_row", "timely"]], on="event_row", suffixes=("", "_ref"))
    ev = ev[ev.duration_s < SHORT_S]
    folds = ev.groupby("fold")[["timely", "timely_ref"]].sum()
    gain = (ev.timely.astype(int) - ev.timely_ref.astype(int)).groupby(ev.subject_id).sum()
    net = int(gain.sum())
    return {**key, "net_timely_short": net, "folds_ahead": int((folds.timely > folds.timely_ref).sum()),
            "folds_not_behind": int((folds.timely >= folds.timely_ref).sum()),
            "top_patient": int(gain.idxmax()) if net > 0 else None,
            "top_patient_share": float(gain.max() / net) if net > 0 else np.nan}


def criteria(m: dict) -> dict:
    """Pass/fail of every frozen criterion for one restricted-vs-Original comparison."""
    c = FROZEN
    out = {"P1": m["d_timely_short"] >= c["P1_min_d_timely_short"] and m["d_timely_short_ci_low"] > c["P1_ci_low_above"],
           "G1": m["d_sensitivity"] >= c["G1_min_d_sensitivity"] and m["d_sensitivity_ci_low"] >= c["G1_min_ci_low"],
           "G2": m["fa_per_h"] <= c["G2_max_fa_ratio"] * m["fa_target"],
           "G3": m["patients_fa_gt1"] <= m["patients_fa_gt1_ref"] + c["G3_max_extra_patients_fa_gt1"],
           "R1": all(m[f"d_timely_short_{e}"] > 0 for e in c["R1_exclusions"]),
           "R2": m["folds_not_behind"] >= c["R2_min_folds_not_behind"],
           "R3": m["top_patient_share"] < c["R3_max_top_patient_share"]}
    out = {k: bool(v) for k, v in out.items()}
    out["supported"] = all(out.values())
    out["P1_adjusted"] = bool(m["d_timely_short"] >= c["P1_min_d_timely_short"] and m["d_timely_short_ci_low_adj"] > c["P1_ci_low_above"])
    out["G1_adjusted"] = bool(m["d_sensitivity"] >= c["G1_min_d_sensitivity"] and m["d_sensitivity_ci_low_adj"] >= c["G1_min_ci_low"])
    out["supported_adjusted"] = out["supported"] and out["P1_adjusted"] and out["G1_adjusted"]
    return out


def sweep(tls: dict, events: pd.DataFrame, assign: dict, protocol, subjects) -> tuple[sf.Curve, sf.Curve]:
    """Standard and timely threshold-step curves from one alarms() call per step and fold."""
    grids = sf.reference_grid(tls, assign)
    fold_tl = {f: tls[cfg.smooth].subset(tls[cfg.smooth].fold == f) for f, (cfg, _) in assign.items()}
    out = {}
    for step in MATCH_STEPS:
        for f, (cfg, thr) in assign.items():
            t = sf.step_threshold(grids[f], thr, step)
            out[step, f] = alarms(fold_tl[f], events, t, t, cfg, protocol)
    curve = lambda col: sf.build_curve(MATCH_STEPS, lambda s: ((fold_tl[f], match_layout(out[s, f], col, False))
                                                                for f in assign), subjects, protocol, events)
    return curve("standard"), curve("timely")


def latency_delta(arm: pd.DataFrame, ref: pd.DataFrame, subjects) -> dict:
    """Median paired latency difference (arm - ref) on seizures both detect with a new alarm; patient bootstrap."""
    both = arm.set_index("event_row")[["subject_id", "latency_s"]].join(ref.set_index("event_row").latency_s.rename("ref"))
    both = both[np.isfinite(both.latency_s) & np.isfinite(both.ref)]
    d = (both.latency_s - both.ref).to_numpy()
    groups = [d[both.subject_id.to_numpy() == s] for s in subjects]
    rng = np.random.default_rng(SEED)
    meds = []
    for _ in range(N_BOOT):
        x = np.concatenate([groups[i] for i in rng.integers(0, len(subjects), len(subjects))])
        meds.append(np.median(x) if len(x) else np.nan)
    lo, hi = np.nanpercentile(meds, [2.5, 97.5])
    return {"n_both_latency": len(d), "d_latency_median_s": float(np.median(d)), "d_latency_ci_low": lo, "d_latency_ci_high": hi}


def actual_rows(key: dict, a: dict, r: dict, subjects) -> tuple[list, list, dict]:
    """Differences (arm - ref) at the actual selections, per fold, and the influence of the top patient."""
    diffs = []
    for label, excl in EXCLUSIONS.items():
        sub = subjects[~np.isin(subjects, excl)]
        row = {**key, "exclusion": label}
        for name_, col, fn in (("sensitivity", "detected", None), ("short", "detected", lambda e: e.duration_s < SHORT_S),
                               ("long", "detected", lambda e: e.duration_s >= SHORT_S), ("timely", "timely", None),
                               ("timely_short", "timely", lambda e: e.duration_s < SHORT_S)):
            row[f"d_{name_}"], row[f"d_{name_}_ci_low"], row[f"d_{name_}_ci_high"] = paired_delta(
                r["events"], a["events"], sub, col, fn)
        pa, pr = a["patients"].set_index("subject_id").loc[sub], r["patients"].set_index("subject_id").loc[sub]
        row["fa_per_h_arm"], row["fa_per_h_ref"] = pa.n_fa.sum() / pa.hours.sum(), pr.n_fa.sum() / pr.hours.sum()
        if not excl:
            row.update(latency_delta(a["events"], r["events"], subjects))
        diffs.append({**row, "label": ACTUAL})

    ev = a["events"][["event_row", "subject_id", "fold", "detected", "timely"]].merge(
        r["events"][["event_row", "detected", "timely"]], on="event_row", suffixes=("_arm", "_ref"))
    folds = []
    for f, g in ev.groupby("fold"):
        pa, pr = a["patients"][a["patients"].fold == f], r["patients"][r["patients"].fold == f]
        folds.append({**key, "fold": int(f), "n_events": len(g), "n_detected_arm": int(g.detected_arm.sum()),
                      "n_detected_ref": int(g.detected_ref.sum()), "n_timely_arm": int(g.timely_arm.sum()),
                      "n_timely_ref": int(g.timely_ref.sum()), "fa_per_h_arm": pa.n_fa.sum() / pa.hours.sum(),
                      "fa_per_h_ref": pr.n_fa.sum() / pr.hours.sum()})
    gain = (ev.detected_arm.astype(int) - ev.detected_ref.astype(int)).groupby(ev.subject_id).sum()
    d_fa = a["patients"].set_index("subject_id").n_fa - r["patients"].set_index("subject_id").n_fa
    net = int(gain.sum())
    influence = {**key, "net_detected": net, "d_false_alarms": int(d_fa.sum()),
                 "n_patients_gain": int((gain > 0).sum()), "n_patients_loss": int((gain < 0).sum()),
                 "folds_ahead": sum(f["n_detected_arm"] > f["n_detected_ref"] for f in folds),
                 "folds_behind": sum(f["n_detected_arm"] < f["n_detected_ref"] for f in folds),
                 "top_patient": int(gain.idxmax()) if net > 0 else None,
                 "top_patient_share": float(gain.max() / net) if net > 0 else np.nan}
    return diffs, folds, influence


def matched_rows(key: dict, arm: dict, ref: dict, target: float, subjects) -> list:
    rows = []
    for label, excl in EXCLUSIONS.items():
        for measure in ("standard", "timely"):
            ca, cr = arm["curves"][measure], ref["curves"][measure]
            if excl:
                ca, cr = restrict_curve(ca, subjects, excl), restrict_curve(cr, subjects, excl)
            for row in matched(ca, cr, fa_points=(target,)):
                rows.append({**key, "exclusion": label, "measure": measure, **row, "label": MATCHED})
    return rows


def gate_rows(key: dict, op: dict, curves: dict, saved: pd.DataFrame) -> list:
    """Step 0 of the sweep must equal the operating point, and the operating point the saved E24 counts."""
    i0 = int(np.flatnonzero(curves["standard"].steps == 0)[0])
    here = {"n_detected": int(op["events"].detected.sum()), "n_false_alarms": int(op["patients"].n_fa.sum()),
            "n_timely": int(op["events"].timely.sum())}
    step0 = {"n_detected": int(curves["standard"].detected[i0].sum()),
             "n_false_alarms": int(curves["standard"].false_alarms[i0].sum()),
             "n_timely": int(curves["timely"].detected[i0].sum())}
    rows = [{**key, "check": f"sweep step 0 {k}", "expected": here[k], "value": step0[k]} for k in here]
    s = saved[(saved.model == key["model"]) & (saved.protocol == key["protocol"]) & np.isclose(saved.fa_target, key["fa_target"])]
    if len(s):
        s = s.iloc[0]
        saved_vals = {"n_detected": int(s.n_detected), "n_false_alarms": int(s.n_false_alarms),
                      "n_timely": int(round(s.timely * s.n_events))}
        rows += [{**key, "check": f"saved {k}", "expected": v, "value": here[k]} for k, v in saved_vals.items()]
    return [{**r, "passed": r["expected"] == r["value"]} for r in rows]


def run() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    digest = write_frozen(OUT, FROZEN)
    t0 = time.time()
    preds = {m: predictions(m) for m in MODELS}
    annotations = load_all_annotations(preds["T-BD"].subject_id.unique())
    subjects = np.sort(preds["T-BD"].subject_id.unique())

    curves = {m: pd.read_parquet(RESULTS_DIR / "operating_points" / f"fold_curves_{m}.parquet") for m in ("T-BD", "T-B")}
    curves = {m: c[c.protocol == "majority"].drop(columns="protocol") for m, c in curves.items()}

    assigns, selection_gate, selected = {}, [], []
    for m in MODELS:
        for target in TARGETS:
            saved = ext_selection(m, MAJORITY, target)
            full = select(curves[m], postprocess_grid(), target)
            selection_gate += [{"model": m, "fa_target": target, "fold": f, "saved": f"{saved[f][0].name}, {saved[f][1]:.6g}",
                                "here": f"{full[f][0].name}, {full[f][1]:.6g}",
                                "passed": full[f][0] == saved[f][0] and np.isclose(full[f][1], saved[f][1], rtol=0, atol=1e-12)}
                               for f in saved]
            for arm, smooth in ARMS.items():
                a = saved if arm == "Original" else select(curves[m], postprocess_grid(smoothing=smooth), target)
                assigns[name(m, arm), target] = a
                selected += [{"model": name(m, arm), "fa_target": target, "fold": f, "config": c.name, "smooth": c.smooth,
                              "min_duration_s": c.min_duration_s, "merge_gap_s": c.merge_gap_s, "threshold": t}
                             for f, (c, t) in a.items()]
    pd.DataFrame(selection_gate).to_csv(OUT / "selection_gate.csv", index=False)
    if not all(g["passed"] for g in selection_gate):
        raise SystemExit("saved Original selections not reproduced; only selection_gate.csv written")
    pd.DataFrame(selected).to_csv(OUT / "selected.csv", index=False)

    saved = pd.read_csv(RESULTS_DIR / "final_evaluation" / "extended" / "operating_points.csv")
    tables = {k: [] for k in ("gate", "operating_points", "actual_differences", "matched_fa", "per_fold", "influence",
                              "timely_short_robustness", "verdict")}
    for target in TARGETS:
        res = {}
        for (n, t), assign in assigns.items():
            if t != target:
                continue
            m = n.split("-S")[0]
            key = {"model": n, "protocol": "majority", "fa_target": target}
            op = operating_point(preds[m], annotations, MAJORITY, assign, subjects)
            tls, events = protocol_timelines(preds[m], annotations, MAJORITY, {c.smooth for c, _ in assign.values()})
            res[n] = {**op, "curves": dict(zip(("standard", "timely"), sweep(tls, events, assign, MAJORITY, subjects)))}
            tables["gate"] += gate_rows(key, op, res[n]["curves"], saved)
            row = op_row(key, op, subjects)
            tables["operating_points"].append({**row, "meets_target": row["fa_per_h"] <= target,
                                               "mean_smooth": np.mean([c.smooth for c, _ in assign.values()]), "label": LABEL})
        print(f"{target:g}: points and sweeps {time.time() - t0:.0f} s", flush=True)
        if not all(g["passed"] for g in tables["gate"]):
            pd.DataFrame(tables["gate"]).to_csv(OUT / "gate.csv", index=False)
            raise SystemExit("gate failed; only gate.csv written")

        points = {r["model"]: r for r in tables["operating_points"] if r["fa_target"] == target}
        pairs = [(name(m, arm), m) for m in MODELS for arm in ("S1", "S3")]
        for arm, ref in pairs:
            key = {"arm": arm, "reference": ref, "protocol": "majority", "fa_target": target}
            diffs, folds, influence = actual_rows(key, res[arm], res[ref], subjects)
            matched = matched_rows(key, res[arm], res[ref], target, subjects)
            robust = timely_short_rows(key, res[arm], res[ref])
            tables["actual_differences"] += diffs
            tables["per_fold"] += folds
            tables["influence"].append(influence)
            tables["matched_fa"] += matched
            tables["timely_short_robustness"].append(robust)
            at = {(r["measure"], r["exclusion"]): r for r in matched if r["fa_point"] == f"{target:g}"}
            std, tim = at["standard", "all patients"], at["timely", "all patients"]
            m = {"fa_target": target, "d_timely_short": tim["d_short"], "d_timely_short_ci_low": tim["d_short_ci_low"],
                 "d_timely_short_ci_high": tim["d_short_ci_high"], "d_sensitivity": std["d_sensitivity"],
                 "d_sensitivity_ci_low": std["d_sensitivity_ci_low"], "d_sensitivity_ci_high": std["d_sensitivity_ci_high"],
                 "fa_per_h": points[arm]["fa_per_h"], "meets_target": points[arm]["fa_per_h"] <= target,
                 "patients_fa_gt1": points[arm]["patients_fa_gt1"], "patients_fa_gt1_ref": points[ref]["patients_fa_gt1"],
                 **{f"d_timely_short_{e}": at["timely", e]["d_short"] for e in FROZEN["R1_exclusions"]},
                 "folds_not_behind": robust["folds_not_behind"], "top_patient_share": robust["top_patient_share"]}
            m["d_timely_short_ci_low_adj"], m["d_timely_short_ci_high_adj"] = adjusted_ci(res[arm], res[ref], "timely", "short", target)
            m["d_sensitivity_ci_low_adj"], m["d_sensitivity_ci_high_adj"] = adjusted_ci(res[arm], res[ref], "standard", "sensitivity", target)
            role = "primary" if arm in PRIMARY and ref == "T-BD" and target == 1.0 else "secondary (descriptive)"
            tables["verdict"].append({"arm": arm, "reference": ref, "role": role, **m, **criteria(m), "label": LABEL})
        print(f"{target:g}: done {time.time() - t0:.0f} s", flush=True)

    for k, rows in tables.items():
        pd.DataFrame(rows).to_csv(OUT / f"{k}.csv", index=False)
    v = pd.DataFrame(tables["verdict"])
    (OUT / "verdict.json").write_text(json.dumps({"frozen_sha256": digest, "label": LABEL,
                                                  "primary": v[v.role == "primary"].to_dict("records")}, indent=2, default=float))
    o = pd.DataFrame(tables["operating_points"])
    pct = ["sensitivity", "sensitivity_short", "timely", "timely_short"]
    o[pct] *= 100
    d = [c for c in v.columns if c.startswith(("d_timely_short", "d_sensitivity")) and "_without" not in c]
    v_pts = v[["arm", "reference", "fa_target", *d]].copy()
    v_pts[d] *= 100
    lines = ["# Lighter smoothing: T-BD and T-B", "", f"**{LABEL}.** Frozen criteria sha256 `{digest}`.", "",
             "## Criteria (primary rows decide; the rest are descriptive)", "",
             md_table(v[["arm", "reference", "fa_target", "role", "P1", "G1", "G2", "G3", "R1", "R2", "R3", "supported",
                         "P1_adjusted", "G1_adjusted", "supported_adjusted"]]), "",
             "## Retrospective matched-rate differences at FA/h = target (points)", "",
             md_table(v_pts.round(1)), "",
             "## Actual cross-fitted operating points", "",
             md_table(o[["model", "fa_target", "fa_per_h", "meets_target", "mean_smooth", *pct, "latency_median_s",
                         "patients_fa_gt1", "patients_no_fa"]].round(2))]
    (OUT / "summary.md").write_text("\n".join(lines) + "\n")
    (OUT / "manifest.json").write_text(json.dumps({"git_head": git_head(), "minutes": round((time.time() - t0) / 60, 1)}, indent=2))
    print(v[["arm", "reference", "fa_target", "role", "P1", "G1", "G2", "G3", "R1", "R2", "R3", "supported", "supported_adjusted"]].to_string(index=False))
    print(f"done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    run()
