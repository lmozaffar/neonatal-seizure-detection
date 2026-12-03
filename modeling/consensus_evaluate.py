"""Saved C1 and A0 predictions scored against two all-three-experts references. No training, no EEG.

    .venv/bin/python -m modeling.consensus_evaluate --stage gate         # reproduce committed results, then stop
    .venv/bin/python -m modeling.consensus_evaluate --stage evaluate     # needs a passed gate

Post hoc and secondary. The majority-vote results in results/phase2/ remain the primary results; nothing here replaces
them and no success criterion is defined. Consensus references drop disputed seizures, so sensitivity tends to rise
whatever the model is: read every C1 number next to A0 under the same reference.

Two references, never pooled (their events differ):
  R330  modeling.protocols.PUBLISHED: all-3 runs of at least 10 s. Shorter all-3 runs are ambiguous.
  R343  all-3 runs of any length, as the concatenated detection rate (cSDR) in Tapani's compute_results_NJS.m.
Both: a false alarm overlaps no second marked by any expert; FA/h hours exclude ambiguous seconds. For R343 those
hours are exactly the evaluable seconds with 0 or 3 votes.

Two threshold sources per reference, never pooled:
  unchanged  the configuration and threshold selected under majority and already saved in selected.csv.
  retuned    selected under the reference's own FA/h, on the other folds.
             R330 reuses the saved published-protocol selection (its candidate thresholds are quantiles of all folds
             pooled, the known gap of METHODOLOGY.md 21.5). R343 is selected here with candidate thresholds computed
             from the other folds only.

Remaining limit of "other folds only": the other folds' scores come from models fitted on the held-out fold's
patients, as for every committed result. Removing that would need retraining.

Matching, false alarms, counts, smoothing, selection order and bootstraps are the existing functions, imported and not
reimplemented: modeling.events (match, fold_counts, scan_down), modeling.protocols, modeling.phase1_froc,
modeling.phase2_evaluate (arm_tables, comparison_row) and modeling.phase1_patients (bootstrap_ci).

Gate (--stage gate), exact equality, any difference stops the run:
  * every published-protocol row of C1 and A0 (both selections, both methods, both FA/h targets) against the saved
    operating_points.csv, and the C1 vs A0 published rows of results/phase2/comparison.csv;
  * R343 recomputed from the raw votes without the protocol code, and against the saved unanimous counts.

Writes only to results/consensus_eval/ and refuses to start until results/temporal_c1/run_manifest.json says complete.
Safeguards are modeling.short_fusion.ResourceGuard's. Runs niced in one process. Inputs and committed results are
hashed before and after; a change stops the run.

Outputs:
  gate.json, reproduction_check_330.csv, reference_check_343.csv, reference_definitions.csv, summary.md,
  run_manifest_gate.json, run_manifest_evaluate.json
  R330_published_ge10s/{unchanged_thresholds,retuned_thresholds}/  and  R343_all3_no_min/{same}/ each hold
  operating_points.csv, comparison.csv (C1 - A0), per_fold.csv, per_patient.csv, selected.csv
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from helsinki.paths import ANNOTATION_CSVS
from modeling import short_fusion as sf
from modeling.common import RESULTS_DIR
from modeling.dual_threshold import N_BOOT, SHORT_S
from modeling.events import COUNT_COLUMNS, FA_TARGETS, load_all_annotations, postprocess_grid, scan_down
from modeling.phase1_froc import (KEYS, METHODS, OUT_DIR as PHASE1_FROC, _rows_of, evaluate_protocol_assignment, load_assignments,
                                  protocol_fold_curves, protocol_timelines)
from modeling.phase1_patients import bootstrap_ci
from modeling.phase1_summary import md_table
from modeling.phase2_evaluate import METHOD, arm_tables, comparison_row
from modeling.phase2_features import COMMITTED_A0
from modeling.protocols import PUBLISHED, UNANIMOUS, Protocol, as_scan_counts

OUT_DIR = RESULTS_DIR / "consensus_eval"
PHASE2_DIR = RESULTS_DIR / "phase2"

R330 = PUBLISHED
R343 = Protocol("consensus_all3_no_min", 3, min_event_s=0, fa_lenient=True, hours_agreed=True)
REFERENCES = {R330.name: "R330_published_ge10s", R343.name: "R343_all3_no_min"}
EVENT_DEFINITIONS = {R330.name: "runs of seconds marked by all 3 experts, lasting at least 10 s; shorter runs are ambiguous",
                     R343.name: "runs of seconds marked by all 3 experts, any length"}
EXPECTED_N = {R330.name: 330, R343.name: 343}

UNCHANGED = "unchanged_thresholds"
RETUNED = "retuned_thresholds"
SOURCE_LABELS = {(R330.name, UNCHANGED): "UNCHANGED: majority-selected configuration and threshold, saved in Phase 1/2",
                 (R330.name, RETUNED): "RETUNED: saved published-protocol selection, other folds, candidate thresholds from pooled folds",
                 (R343.name, UNCHANGED): "UNCHANGED: majority-selected configuration and threshold, saved in Phase 1/2",
                 (R343.name, RETUNED): "RETUNED: consensus FA/h on the other folds, candidate thresholds from the other folds only"}

POINT_COLUMNS = ["hours", "n_events", "n_events_unevaluable", "n_detected", "n_missed", "n_detections", "n_false_alarms",
                 "n_false_alarms_lenient", "n_bridging", "background_s", "flagged_background_s", "hours_agreed", "sensitivity",
                 "fa_per_h", "fa_per_h_lenient", "fa_per_h_agreed", "fa_per_h_protocol", "n_false_alarms_protocol", "hours_protocol",
                 "background_flagged_frac", "latency_median_s"]
UNANIMOUS_SHARED = [c for c in POINT_COLUMNS if c not in ("fa_per_h_protocol", "n_false_alarms_protocol", "hours_protocol")]
NOT_COMPARED = {"arm", "reference", "protocol", "method", "primary", "success"}


@dataclass(frozen=True)
class Arm:
    name: str
    predictions: Path
    froc_dir: Path
    model: str
    feature_set: str


@dataclass(frozen=True)
class Sources:
    arms: tuple
    comparison_csv: Path
    protocol_counts_csv: Path
    annotation_files: tuple
    tbd_manifest: Path

    def arm(self, name: str) -> Arm:
        return next(a for a in self.arms if a.name == name)

    def input_files(self) -> list[Path]:
        files = [self.comparison_csv, self.protocol_counts_csv, *self.annotation_files]
        for a in self.arms:
            files += [a.predictions, a.froc_dir / "selected.csv", a.froc_dir / "operating_points.csv"]
        return files


DEFAULT_SOURCES = Sources(
    arms=(Arm("A0", COMMITTED_A0, PHASE1_FROC, "SVC", "set2"),
          Arm("C1", PHASE2_DIR / "predictions" / "predictions_C1_phase2.parquet", PHASE2_DIR / "froc", "C1", "phase2")),
    comparison_csv=PHASE2_DIR / "comparison.csv",
    protocol_counts_csv=PHASE1_FROC / "protocol_counts.csv",
    annotation_files=tuple(ANNOTATION_CSVS.values()),
    tbd_manifest=RESULTS_DIR / "temporal_c1" / "run_manifest.json")


def check_out_dir(out_dir: Path, root: Path = OUT_DIR) -> None:
    out, allowed = Path(out_dir).resolve(), Path(root).resolve()
    if out != allowed and allowed not in out.parents:
        raise SystemExit(f"refusing to write to {out}: outputs must be inside {allowed}")


def require_tbd_complete(manifest: Path) -> None:
    status = json.loads(Path(manifest).read_text()).get("status") if Path(manifest).exists() else "missing"
    if status != "complete":
        raise SystemExit(f"the T-BD experiment is not finished ({manifest}: status {status}); not starting")


def hash_files(files) -> dict:
    return {str(p): sf.sha256_file(p) for p in files}


def other_fold_curves(timelines: dict, events: pd.DataFrame, configs) -> dict:
    """{held-out fold: per-(configuration, threshold, fold) counts of the other folds}.

    Passing subset timelines to protocol_fold_curves makes its candidate thresholds quantiles of those folds' scores.
    """
    folds = sorted(int(f) for f in np.unique(next(iter(timelines.values())).fold))
    return {f: protocol_fold_curves({k: tl.subset(tl.fold != f) for k, tl in timelines.items()}, events, list(configs)) for f in folds}


def choose_other_folds(curves: dict, configs, protocol: Protocol, fa_target: float) -> tuple[dict, list[dict]]:
    """Per held-out fold: the choice of modeling.phase1_froc.choose, given only that fold's other-fold curves."""
    assignment, rows = {}, []
    for fold, fc in curves.items():
        if fold in set(fc.fold.unique()):
            raise ValueError(f"curves for held-out fold {fold} contain that fold")
        scan = as_scan_counts(fc, protocol)
        best = {cfg: scan_down(_rows_of(scan, cfg).groupby("threshold")[COUNT_COLUMNS].sum().reset_index(), fa_target) for cfg in configs}
        cfg = sorted(configs, key=lambda c: (-float(best[c].sensitivity), float(best[c].fa_per_h), c))[0]
        assignment[fold] = (cfg, float(best[cfg].threshold))
        rows.append({"fold": fold, "other_sensitivity": float(best[cfg].sensitivity), "other_fa_per_h": float(best[cfg].fa_per_h)})
    return assignment, rows


def saved_assignment(arm: Arm, protocol_name: str, target: float, method: str = METHOD) -> dict:
    return load_assignments(arm.froc_dir, arm.model, arm.feature_set, protocol_name, target)[method]


def same(expected, actual) -> bool:
    a, b = float(expected), float(actual)
    return (np.isnan(a) and np.isnan(b)) or a == b


def check_rows(kind: str, key: str, expected, actual, columns) -> list[dict]:
    return [{"kind": kind, "key": key, "column": c, "expected": float(expected[c]), "actual": float(actual[c]),
             "passed": same(expected[c], actual[c])} for c in columns]


def one_row(frame: pd.DataFrame, what: str) -> pd.Series:
    if len(frame) != 1:
        raise SystemExit(f"expected one saved row for {what}, found {len(frame)}")
    return frame.iloc[0]


def saved_point(arm: Arm, protocol: str, choice: str, method: str, target: float) -> pd.Series:
    p = pd.read_csv(arm.froc_dir / "operating_points.csv")
    return one_row(p[(p.model == arm.model) & (p.feature_set == arm.feature_set) & (p.protocol == protocol) & (p.choice == choice)
                     & (p.method == method) & np.isclose(p.fa_target, target)], f"{arm.name} {protocol} {choice} {method} {target}")


def reproduce_330(predictions: dict, annotations: dict, sources: Sources, n_boot: int) -> pd.DataFrame:
    rows = []
    for arm in sources.arms:
        smoothings = {cfg.smooth for name in ("majority", R330.name) for t in FA_TARGETS for m in METHODS
                      for cfg, _ in saved_assignment(arm, name, t, m).values()}
        timelines, events = protocol_timelines(predictions[arm.name], annotations, R330, smoothings)
        for target in FA_TARGETS:
            for method in METHODS:
                for choice, selected_under in (("own protocol", R330.name), ("majority choice", "majority")):
                    actual = evaluate_protocol_assignment(timelines, events, saved_assignment(arm, selected_under, target, method), R330)
                    key = f"{arm.name}|{choice}|{method}|{target}"
                    rows += check_rows("operating_point", key, saved_point(arm, R330.name, choice, method, target), actual, POINT_COLUMNS)
    saved = pd.read_csv(sources.comparison_csv)
    a0, c1 = sources.arm("A0"), sources.arm("C1")
    for target in FA_TARGETS:
        expected = one_row(saved[(saved.arm == "C1") & (saved.reference == "A0") & (saved.protocol == R330.name)
                                 & np.isclose(saved.fa_target, target)], f"comparison {target}")
        tables = {arm.name: arm_tables(predictions[arm.name], annotations, R330, saved_assignment(arm, R330.name, target)) for arm in (a0, c1)}
        actual = comparison_row("C1", "A0", False, R330.name, target, tables["C1"], tables["A0"], n_boot)
        columns = [c for c in saved.columns if c not in NOT_COMPARED]
        rows += check_rows("comparison", f"C1-A0|own protocol|{METHOD}|{target}", expected, actual, columns)
    return pd.DataFrame(rows)


def raw_vote_counts(tl, annotations: dict) -> dict:
    """R343 from the raw votes, without modeling.protocols: disagreements with the timeline, events and agreed seconds."""
    wrong_event = wrong_ambiguous = n_events = agreed = 0
    for sid in np.unique(tl.subject_id):
        keep = np.flatnonzero(tl.subject_id == sid)[:-1]               # the last second is the separator
        n, ann = len(keep), annotations[int(sid)]
        m = min(n, ann.shape[1])
        votes = np.zeros(n, int)
        marks = ann[:, :m]
        complete = np.isfinite(marks).all(axis=0)
        votes[:m] = np.where(complete, (marks == 1).sum(axis=0), 0)
        seizure, ambiguous = votes == 3, (votes == 1) | (votes == 2)
        wrong_event += int(((tl.event[keep] >= 0) != seizure).sum())
        wrong_ambiguous += int((tl.ambiguous[keep] != ambiguous).sum())
        n_events += int((seizure & ~np.r_[False, seizure[:-1]]).sum())
        agreed += int((tl.evaluable[keep] & ~ambiguous).sum())
    return {"wrong_event_seconds": wrong_event, "wrong_ambiguous_seconds": wrong_ambiguous, "n_events": n_events, "agreed_s": agreed}


def check_343(predictions: dict, annotations: dict, sources: Sources) -> pd.DataFrame:
    """R343's definition, from the raw votes and against the saved unanimous counts (same events and ambiguous seconds)."""
    a0 = sources.arm("A0")
    smoothings = {cfg.smooth for t in FA_TARGETS for m in METHODS for cfg, _ in saved_assignment(a0, "majority", t, m).values()}
    timelines, events = protocol_timelines(predictions["A0"], annotations, R343, smoothings)
    _, unanimous_events = protocol_timelines(predictions["A0"], annotations, UNANIMOUS, {min(smoothings)})
    tl = timelines[min(smoothings)]
    raw = raw_vote_counts(tl, annotations)
    counts = pd.read_csv(sources.protocol_counts_csv)
    saved = one_row(counts[counts.protocol == UNANIMOUS.name], "unanimous protocol counts")
    evaluable_events = events[events.evaluable_s > 0]
    rows = check_rows("raw_votes", "disagreeing seconds", {"wrong_event_seconds": 0, "wrong_ambiguous_seconds": 0}, raw,
                      ["wrong_event_seconds", "wrong_ambiguous_seconds"])
    rows += check_rows("raw_votes", "events", {"n_events": len(events)}, raw, ["n_events"])
    rows += check_rows("raw_votes", "agreed hours", {"agreed_h": (tl.evaluable & ~tl.ambiguous).sum() / 3600}, {"agreed_h": raw["agreed_s"] / 3600}, ["agreed_h"])
    actual_counts = {"n_events": len(evaluable_events), "n_events_unevaluable": int((events.evaluable_s == 0).sum()),
                     "n_patients_with_events": int(evaluable_events.subject_id.nunique()),
                     "hours": tl.evaluable.sum() / 3600, "hours_agreed": (tl.evaluable & ~tl.ambiguous).sum() / 3600}
    rows += check_rows("protocol_counts", UNANIMOUS.name, saved, actual_counts, list(actual_counts))
    rows.append({"kind": "same_events", "key": UNANIMOUS.name, "column": "events_equal", "expected": 1.0,
                 "actual": float(events.equals(unanimous_events)), "passed": bool(events.equals(unanimous_events))})
    for target in FA_TARGETS:
        for method in METHODS:
            expected = saved_point(a0, UNANIMOUS.name, "majority choice", method, target)
            actual = evaluate_protocol_assignment(timelines, events, saved_assignment(a0, "majority", target, method), R343)
            key = f"A0|majority choice|{method}|{target}"
            rows += check_rows("unanimous_counts", key, expected, actual, UNANIMOUS_SHARED)
            renamed = {"fa_per_h_protocol": expected.fa_per_h_agreed, "n_false_alarms_protocol": expected.n_false_alarms_lenient,
                       "hours_protocol": expected.hours_agreed}
            rows += check_rows("r343_fa_definition", key, renamed, actual, list(renamed))
    return pd.DataFrame(rows)


def check_inputs(predictions: dict, expected_n: dict | None, check_330: pd.DataFrame, check_343_rows: pd.DataFrame) -> pd.DataFrame:
    folds = {name: p.groupby("subject_id").fold.first() for name, p in predictions.items()}
    equal = folds["A0"].equals(folds["C1"])
    rows = [{"kind": "inputs", "key": "A0 and C1", "column": "same_patient_folds", "expected": 1.0, "actual": float(equal), "passed": bool(equal)}]
    if expected_n is not None:
        found = {R330.name: check_330[(check_330.kind == "operating_point") & (check_330.column == "n_events")].actual.iloc[0],
                 R343.name: check_343_rows[(check_343_rows.kind == "protocol_counts") & (check_343_rows.column == "n_events")].actual.iloc[0]}
        rows += check_rows("expected_events", "evaluable events", expected_n, found, list(expected_n))
    return pd.DataFrame(rows)


def run_gate(predictions: dict, annotations: dict, sources: Sources, n_boot: int = N_BOOT, expected_n: dict | None = EXPECTED_N) -> tuple[pd.DataFrame, pd.DataFrame]:
    first = reproduce_330(predictions, annotations, sources, n_boot)
    second = check_343(predictions, annotations, sources)
    return pd.concat([first, check_inputs(predictions, expected_n, first, second)], ignore_index=True), second


def selection_rows(assignment: dict, extra: list[dict] | None = None) -> pd.DataFrame:
    rows = [{"fold": f, "config": cfg.name, **dict(zip(KEYS, [cfg.smooth, cfg.min_duration_s, cfg.merge_gap_s])), "threshold": t}
            for f, (cfg, t) in assignment.items()]
    out = pd.DataFrame(rows)
    return out.merge(pd.DataFrame(extra), on="fold") if extra else out


def operating_row(tables: dict, n_boot: int) -> dict:
    pooled, table = tables["pooled"], tables["table"]
    short = table.assign(n_detected=table.n_detected_short, n_events=table.n_events_short)
    ci = bootstrap_ci(table, n_boot)
    short_ci = bootstrap_ci(short, n_boot)
    seizure = table[table.n_events > 0]
    return {"n_events": int(table.n_events.sum()), "n_detected": int(table.n_detected.sum()), "sensitivity": pooled["sensitivity"],
            "sensitivity_ci_low": ci["sensitivity_ci_low"], "sensitivity_ci_high": ci["sensitivity_ci_high"],
            "n_events_short": int(table.n_events_short.sum()), "n_detected_short": int(table.n_detected_short.sum()),
            "sensitivity_short": table.n_detected_short.sum() / table.n_events_short.sum() if table.n_events_short.sum() else np.nan,
            "sensitivity_short_ci_low": short_ci["sensitivity_ci_low"], "sensitivity_short_ci_high": short_ci["sensitivity_ci_high"],
            "n_false_alarms": int(pooled["n_false_alarms_protocol"]), "hours": pooled["hours_protocol"], "fa_per_h": pooled["fa_per_h_protocol"],
            "fa_per_h_ci_low": ci["fa_per_h_ci_low"], "fa_per_h_ci_high": ci["fa_per_h_ci_high"],
            "n_patients": len(table), "n_seizure_patients": len(seizure), "seizure_patients_none_detected": int((seizure.n_detected == 0).sum()),
            "latency_median_s": pooled["latency_median_s"], "n_bridging": int(pooled["n_bridging"]),
            "background_flagged_frac": pooled["background_flagged_frac"]}


def fold_rows(tables: dict) -> pd.DataFrame:
    patients, ev = tables["patients"], tables["events"]
    f = patients.groupby("fold").agg(n_events=("n_events", "sum"), n_detected=("n_detected", "sum"), n_false_alarms=("n_false_alarms_protocol", "sum"),
                                     hours=("hours_protocol", "sum"), n_seizure_patients=("n_events", lambda s: int((s > 0).sum())),
                                     config=("config", "first"), threshold=("threshold", "first"))
    short = ev[ev.duration_s < SHORT_S].groupby("fold").detected.agg(["size", "sum"]).reindex(f.index, fill_value=0)
    f["n_events_short"], f["n_detected_short"] = short["size"], short["sum"].astype(int)
    f["sensitivity"] = f.n_detected / f.n_events.where(f.n_events > 0)
    f["sensitivity_short"] = f.n_detected_short / f.n_events_short.where(f.n_events_short > 0)
    f["fa_per_h"] = f.n_false_alarms / f.hours
    return f.reset_index()


def evaluate_all(predictions: dict, annotations: dict, sources: Sources, configs, n_boot: int = N_BOOT, fa_targets=FA_TARGETS, progress=lambda _: None) -> dict:
    """{(reference name, threshold source): {table name: frame}} and the R343 retuned selections inside."""
    retuned = {}
    for arm in sources.arms:
        progress(f"selecting on other folds: {arm.name}")
        timelines, events = protocol_timelines(predictions[arm.name], annotations, R343, {c.smooth for c in configs})
        curves = other_fold_curves(timelines, events, configs)
        for target in fa_targets:
            retuned[arm.name, target] = choose_other_folds(curves, configs, R343, target)

    results = {}
    for reference in (R330, R343):
        for source in (UNCHANGED, RETUNED):
            progress(f"scoring {REFERENCES[reference.name]} {source}")
            parts = {k: [] for k in ("operating_points", "comparison", "per_fold", "per_patient", "selected")}
            for target in fa_targets:
                tables = {}
                for arm in sources.arms:
                    extra = None
                    if source == UNCHANGED:
                        assignment = saved_assignment(arm, "majority", target)
                    elif reference is R330:
                        assignment = saved_assignment(arm, R330.name, target)
                    else:
                        assignment, extra = retuned[arm.name, target]
                    t = tables[arm.name] = arm_tables(predictions[arm.name], annotations, reference, assignment)
                    key = {"reference": REFERENCES[reference.name], "threshold_source": source, "model": arm.name, "fa_target": target}
                    parts["operating_points"].append({**key, "realised_fa_above_target": False, **operating_row(t, n_boot)})
                    parts["operating_points"][-1]["realised_fa_above_target"] = bool(parts["operating_points"][-1]["fa_per_h"] > target)
                    parts["per_fold"].append(fold_rows(t).assign(**key))
                    parts["per_patient"].append(t["patients"].assign(**key))
                    parts["selected"].append(selection_rows(assignment, extra).assign(**key))
                row = comparison_row("C1", "A0", False, reference.name, target, tables["C1"], tables["A0"], n_boot)
                row = {k: v for k, v in row.items() if k not in ("primary", "success", "protocol", "reference")}
                parts["comparison"].append({"reference": REFERENCES[reference.name], "threshold_source": source, "comparator": "A0", **row})
            results[reference.name, source] = {"operating_points": pd.DataFrame(parts["operating_points"]), "comparison": pd.DataFrame(parts["comparison"]),
                                               **{k: pd.concat(parts[k], ignore_index=True) for k in ("per_fold", "per_patient", "selected")}}
    return results


def _pct(x, low=None, high=None) -> str:
    return f"{100 * x:.1f}%" + (f" [{100 * low:.1f}, {100 * high:.1f}]" if low is not None else "")


def reference_definitions() -> pd.DataFrame:
    return pd.DataFrame([{"reference": REFERENCES[p.name], "events": EVENT_DEFINITIONS[p.name], "expected_evaluable_events": EXPECTED_N[p.name],
                          "false_alarm": "detection overlapping no second marked by any expert",
                          "fa_hours": "evaluable seconds not ambiguous (R343: 0 or 3 votes; R330 also excludes all-3 runs under 10 s)"} for p in (R330, R343)])


def summary_md(results: dict) -> str:
    out = ["# Consensus-reference evaluation of saved predictions", "",
           "**Post hoc, secondary, no success criterion.** Majority-vote results in `results/phase2/` stay primary and were not recomputed. "
           "Models were trained on majority-derived labels. Detection is causal with no collar, so these numbers are not directly comparable with published cSDR values. "
           "Selection folds' scores come from models fitted on the held-out patients. Compare C1 with A0 under the same reference and threshold source only.", "",
           "R330 and R343 have different events and must not be pooled or compared as if one were an improvement on the other.", ""]
    for reference in (R330, R343):
        out += [f"# {REFERENCES[reference.name]}", "", f"Events: {EVENT_DEFINITIONS[reference.name]}.", ""]
        for source in (UNCHANGED, RETUNED):
            r = results[reference.name, source]
            op = r["operating_points"]
            out += [f"## {SOURCE_LABELS[reference.name, source]}", ""]
            out += [md_table(pd.DataFrame([{
                "model": x.model, "FA/h target": x.fa_target, "detected / events": f"{x.n_detected} / {x.n_events}",
                "sensitivity [95% CI]": _pct(x.sensitivity, x.sensitivity_ci_low, x.sensitivity_ci_high),
                "short detected / events": f"{x.n_detected_short} / {x.n_events_short}",
                "short sensitivity [95% CI]": _pct(x.sensitivity_short, x.sensitivity_short_ci_low, x.sensitivity_short_ci_high),
                "false alarms / h": f"{x.n_false_alarms} / {x.hours:.2f}",
                "FA/h [95% CI]": f"{x.fa_per_h:.3f} [{x.fa_per_h_ci_low:.3f}, {x.fa_per_h_ci_high:.3f}]",
                "above target": "yes" if x.realised_fa_above_target else "no"} for x in op.itertuples()])), ""]
            out += ["C1 minus A0, paired patient bootstrap:", ""]
            out += [md_table(pd.DataFrame([{
                "FA/h target": x.fa_target, "Δ sensitivity [95% CI], points": f"{100 * x.d_sensitivity:+.1f} [{100 * x.d_sensitivity_ci_low:.1f}, {100 * x.d_sensitivity_ci_high:.1f}]",
                "Δ short CI, points": f"[{100 * x.d_sensitivity_short_ci_low:.1f}, {100 * x.d_sensitivity_short_ci_high:.1f}]",
                "Δ FA/h CI": f"[{x.d_fa_per_h_ci_low:.3f}, {x.d_fa_per_h_ci_high:.3f}]"} for x in r["comparison"].itertuples()])), ""]
            out += ["Per fold:", ""]
            out += [md_table(pd.DataFrame([{
                "model": x.model, "FA/h target": x.fa_target, "fold": x.fold, "detected / events": f"{x.n_detected} / {x.n_events}",
                "short": f"{x.n_detected_short} / {x.n_events_short}", "FA/h": f"{x.fa_per_h:.2f}"} for x in r["per_fold"].itertuples()])), ""]
    return "\n".join(out)


def write_csv(path: Path, frame: pd.DataFrame, guard) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.atomic_write(path, frame.to_csv(index=False).encode(), guard)


def write_results(results: dict, out_dir: Path, guard) -> None:
    for (reference, source), tables in results.items():
        for name, frame in tables.items():
            write_csv(Path(out_dir) / REFERENCES[reference] / source / f"{name}.csv", frame, guard)
    write_csv(Path(out_dir) / "reference_definitions.csv", reference_definitions(), guard)
    sf.atomic_write(Path(out_dir) / "summary.md", summary_md(results).encode(), guard)


def stage_gate(predictions, annotations, sources: Sources, out_dir: Path, guard, n_boot: int = N_BOOT, expected_n=EXPECTED_N, hashes: dict | None = None) -> bool:
    first, second = run_gate(predictions, annotations, sources, n_boot, expected_n)
    write_csv(Path(out_dir) / "reproduction_check_330.csv", first, guard)
    write_csv(Path(out_dir) / "reference_check_343.csv", second, guard)
    passed = bool(first.passed.all() and second.passed.all())
    sf.write_json(Path(out_dir) / "gate.json", {"passed": passed, "n_checked": len(first) + len(second), "n_failed": int((~first.passed).sum() + (~second.passed).sum()),
                                                "input_sha256": hashes or {}}, guard)
    return passed


def require_gate(out_dir: Path, hashes: dict) -> None:
    path = Path(out_dir) / "gate.json"
    gate = json.loads(path.read_text()) if path.exists() else {}
    if not gate.get("passed"):
        raise SystemExit(f"{path} is missing or did not pass; run and review --stage gate first")
    if gate.get("input_sha256") != hashes:
        raise SystemExit("inputs changed since the gate passed; run --stage gate again")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--stage", choices=["gate", "evaluate"], required=True)
    args = parser.parse_args()
    check_out_dir(OUT_DIR)
    require_tbd_complete(DEFAULT_SOURCES.tbd_manifest)
    os.nice(10)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    guard = sf.ResourceGuard(OUT_DIR)
    started = time.time()
    protected = DEFAULT_SOURCES.input_files() + [DEFAULT_SOURCES.tbd_manifest, PHASE2_DIR / "per_patient.csv", PHASE2_DIR / "per_fold.csv", PHASE2_DIR / "summary.md"]
    inputs = hash_files(DEFAULT_SOURCES.input_files())
    before = hash_files(protected)
    if args.stage == "evaluate":
        require_gate(OUT_DIR, inputs)
    try:
        guard.check_start()
        with guard.watching():
            predictions = {a.name: pd.read_parquet(a.predictions) for a in DEFAULT_SOURCES.arms}
            annotations = load_all_annotations(set(predictions["A0"].subject_id.unique()))
            if args.stage == "gate":
                passed = stage_gate(predictions, annotations, DEFAULT_SOURCES, OUT_DIR, guard, hashes=inputs)
                status = "gate_passed" if passed else "gate_failed"
            else:
                results = evaluate_all(predictions, annotations, DEFAULT_SOURCES, postprocess_grid(), progress=lambda m: print(m, flush=True))
                write_results(results, OUT_DIR, guard)
                status = "complete"
    except sf.ResourceStop as e:
        print(f"stopped by a safeguard: {e}", file=sys.stderr)
        raise SystemExit(2) from e
    if hash_files(protected) != before:
        raise SystemExit("an input or committed result changed during the run; do not use these outputs")
    head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=Path(__file__).parent).stdout.strip()
    sf.write_json(OUT_DIR / f"run_manifest_{args.stage}.json", {"status": status, "git_head": head, "elapsed_s": time.time() - started, "n_boot": N_BOOT,
                                                                 "seed": 0, "protected_sha256": before}, guard)
    print(status, flush=True)
    if status == "gate_failed":
        raise SystemExit("the gate failed: see reproduction_check_330.csv and reference_check_343.csv")


if __name__ == "__main__":
    main()
