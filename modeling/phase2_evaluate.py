"""Phase 2: event-level comparison of the arms with the Phase 1 evaluation.

    .venv/bin/python -m modeling.phase2_evaluate                  # every arm

Needs results/phase2/a0_check.json to have passed and the arm predictions from
modeling.phase2_features. A0 is the committed SVC set-2 predictions with its Phase 1
choices (results/phase1/froc/selected.csv), so its grid is not swept again. Each
other arm goes through modeling.phase1_froc.run_model: majority and published
protocols, FA/h targets of modeling.events, thresholds and postprocessing chosen
on the other folds only.

Primary comparisons (A1, C0, C1 against A0; majority, postprocessed, <= 1 FA/h): success
is a sensitivity gain of at least 5 points whose paired patient-bootstrap 95% CI lies
above 0, at a realised FA/h of at most 1.10. The three comparisons are not corrected
for multiplicity. S against A0, C1 against A1 and C1 against C0 are descriptive.

Outputs in --out-dir (inside results/phase2/):
  froc/operating_points.csv, froc/selected.csv
  comparison.csv, per_patient.csv, per_fold.csv, summary.md
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from modeling.common import RESULTS_DIR
from modeling.dual_threshold import N_BOOT, SEED, paired_bootstrap, patient_table
from modeling.events import FA_TARGETS, load_all_annotations, match, postprocess_grid
from modeling.phase1_froc import (OUT_DIR as PHASE1_FROC, evaluate_protocol_assignment, load_assignments,
                                  protocol_timelines, run_model)
from modeling.phase1_patients import patient_rows
from modeling.phase1_summary import md_table
from modeling.phase2_features import ARMS, COMMITTED_A0, FEATURE_SET_NAME, OUT_DIR, check_out_dir
from modeling.protocols import MAJORITY, PUBLISHED, Protocol

PROTOCOL_LIST = [MAJORITY, PUBLISHED]         # majority first, as run_model expects
METHOD = "postprocessed"
PRIMARY_TARGET = 1.0
MIN_GAIN = 0.05
MAX_REALISED_FA = 1.10
COMPARISONS = [("A1", "A0", True), ("C0", "A0", True), ("C1", "A0", True),
               ("S", "A0", False), ("C1", "A1", False), ("C1", "C0", False)]


def meets_success(gain: float, ci_low: float, realised_fa: float) -> bool:
    return bool(gain >= MIN_GAIN and ci_low > 0 and realised_fa <= MAX_REALISED_FA)


def event_rows(timelines: dict, events: pd.DataFrame, assignment: dict) -> pd.DataFrame:
    """One row per evaluable event of the assigned folds: detected, latency_s (floored at 0)."""
    rows = []
    for fold, (cfg, threshold) in assignment.items():
        tl = timelines[cfg.smooth].subset(timelines[cfg.smooth].fold == fold)
        m = match(tl, threshold, len(events), cfg.min_duration_s, cfg.merge_gap_s)
        ids = events.index[(events.fold == fold) & (events.evaluable_s > 0)]
        e = events.loc[ids, ["subject_id", "fold", "start_s", "duration_s"]].copy()
        e["detected"] = m["event_detected"][ids]
        e["latency_s"] = np.maximum(0, m["event_alarm_s"][ids] - e.start_s)
        rows.append(e)
    return pd.concat(rows).rename_axis("event_row").reset_index()


def arm_tables(pred: pd.DataFrame, annotations, protocol: Protocol, assignment: dict) -> dict:
    """Pooled metrics, per-patient table for the bootstrap, event rows and the full patient rows of one arm."""
    timelines, events = protocol_timelines(pred, annotations, protocol, {cfg.smooth for cfg, _ in assignment.values()})
    patients = patient_rows(timelines, events, assignment, protocol)
    ev = event_rows(timelines, events, assignment)
    pooled = evaluate_protocol_assignment(timelines, events, assignment, protocol)
    table = patient_table(ev, patients[["subject_id", "n_false_alarms_protocol", "hours_protocol"]])
    return {"pooled": pooled, "table": table, "events": ev, "patients": patients}


def comparison_row(arm: str, ref: str, primary: bool, protocol: str, target: float, a: dict, r: dict, n_boot: int) -> dict:
    boot = paired_bootstrap(r["table"], a["table"], r["events"], a["events"], n_boot=n_boot, seed=SEED)
    short = lambda t: t.n_detected_short.sum() / t.n_events_short.sum()
    zero = lambda t: int(((t.n_events > 0) & (t.n_detected == 0)).sum())
    row = {"arm": arm, "reference": ref, "protocol": protocol, "fa_target": target, "method": METHOD,
           "sensitivity_arm": a["pooled"]["sensitivity"], "sensitivity_ref": r["pooled"]["sensitivity"],
           "sensitivity_short_arm": short(a["table"]), "sensitivity_short_ref": short(r["table"]),
           "fa_per_h_arm": a["pooled"]["fa_per_h_protocol"], "fa_per_h_ref": r["pooled"]["fa_per_h_protocol"],
           "latency_median_arm_s": a["pooled"]["latency_median_s"], "latency_median_ref_s": r["pooled"]["latency_median_s"],
           "seizure_patients_none_detected_arm": zero(a["table"]), "seizure_patients_none_detected_ref": zero(r["table"]),
           **boot}
    row["d_sensitivity"] = row["sensitivity_arm"] - row["sensitivity_ref"]
    row["primary"] = primary and protocol == MAJORITY.name and np.isclose(target, PRIMARY_TARGET)
    row["success"] = meets_success(row["d_sensitivity"], row["d_sensitivity_ci_low"], row["fa_per_h_arm"]) if row["primary"] else None
    return row


def _sweep(arm: str, pred: pd.DataFrame, annotations, configs) -> tuple[str, dict]:
    return arm, run_model(pred, annotations, PROTOCOL_LIST, configs, FA_TARGETS)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--arms", nargs="+", default=ARMS, choices=ARMS)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--n-boot", type=int, default=N_BOOT)
    parser.add_argument("--n-jobs", type=int, default=4)
    args = parser.parse_args()
    check_out_dir(args.out_dir)
    check_path = args.out_dir / "a0_check.json"
    if not (check_path.exists() and json.loads(check_path.read_text())["passed"]):
        raise SystemExit(f"{check_path} is missing or did not pass; A0 cannot be taken from Phase 1")
    froc_dir = args.out_dir / "froc"
    froc_dir.mkdir(parents=True, exist_ok=True)

    predictions = {arm: pd.read_parquet(args.out_dir / "predictions" / f"predictions_{arm}_{FEATURE_SET_NAME}.parquet")
                   for arm in args.arms}
    predictions["A0"] = pd.read_parquet(COMMITTED_A0)
    annotations = load_all_annotations(set(predictions["A0"].subject_id.unique()))

    swept = Parallel(n_jobs=args.n_jobs)(delayed(_sweep)(arm, predictions[arm], annotations, postprocess_grid())
                                         for arm in args.arms)
    selected, points = [], []
    for arm, out in swept:
        selected += [{"model": arm, "feature_set": FEATURE_SET_NAME, **r} for r in out["selected"]]
        points += [{"model": arm, "feature_set": FEATURE_SET_NAME, **r} for r in out["points"]]
    pd.DataFrame(selected).to_csv(froc_dir / "selected.csv", index=False)
    pd.DataFrame(points).to_csv(froc_dir / "operating_points.csv", index=False)

    comparison, per_patient, per_fold = [], [], []
    for protocol in PROTOCOL_LIST:
        for target in FA_TARGETS:
            tables = {"A0": arm_tables(predictions["A0"], annotations, protocol,
                                       load_assignments(PHASE1_FROC, "SVC", "set2", protocol.name, target)[METHOD])}
            for arm in args.arms:
                tables[arm] = arm_tables(predictions[arm], annotations, protocol,
                                         load_assignments(froc_dir, arm, FEATURE_SET_NAME, protocol.name, target)[METHOD])
            for arm, t in tables.items():
                key = {"arm": arm, "protocol": protocol.name, "fa_target": target}
                per_patient.append(t["patients"].assign(**key))
                f = t["patients"].groupby("fold")[["n_events", "n_detected", "n_false_alarms_protocol", "hours_protocol"]].sum()
                per_fold.append(f.assign(sensitivity=f.n_detected / f.n_events,
                                         fa_per_h=f.n_false_alarms_protocol / f.hours_protocol, **key).reset_index())
            for arm, ref, primary in COMPARISONS:
                if arm in tables and ref in tables:
                    comparison.append(comparison_row(arm, ref, primary, protocol.name, target, tables[arm], tables[ref], args.n_boot))

    comparison = pd.DataFrame(comparison)
    comparison.to_csv(args.out_dir / "comparison.csv", index=False)
    pd.concat(per_patient, ignore_index=True).to_csv(args.out_dir / "per_patient.csv", index=False)
    pd.concat(per_fold, ignore_index=True).to_csv(args.out_dir / "per_fold.csv", index=False)

    show = ["arm", "reference", "protocol", "fa_target", "sensitivity_arm", "sensitivity_ref", "d_sensitivity_ci_low",
            "d_sensitivity_ci_high", "sensitivity_short_arm", "sensitivity_short_ref", "fa_per_h_arm", "fa_per_h_ref",
            "latency_median_arm_s", "latency_median_ref_s", "seizure_patients_none_detected_arm", "primary", "success"]
    summary = f"# Phase 2 comparison ({METHOD})\n\n" + md_table(comparison[show]) + "\n"
    (args.out_dir / "summary.md").write_text(summary)
    print(comparison[show].round(3).to_string(index=False))
    print(f"\nsaved {args.out_dir}")


if __name__ == "__main__":
    main()
