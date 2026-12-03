"""Short-seizure postprocessing of the committed Phase 2 A1 and C1 predictions.

    .venv/bin/python -m modeling.short_postprocess --confirm-real-data --stage gate         # reproduction gate only
    .venv/bin/python -m modeling.short_postprocess --confirm-real-data --stage loss         # needs a passed gate
    .venv/bin/python -m modeling.short_postprocess --confirm-real-data --stage experiment   # needs the loss stage

Each stage needs its own approval. Without --confirm-real-data the command refuses to start.
Retrains nothing and reads no EEG.

EXPLORATORY AND PATIENT-CROSS-FITTED, NOT STRICTLY NESTED OR FULLY LEAKAGE-FREE. Fold f's rows are removed
before anything is selected for f, but the scores of a selection fold come from a model trained on every
other fold, including f. The hypotheses also came from reviewing held-out results on all five folds. A
positive result is internal evidence only.

Inputs, checked against frozen SHA-256 values: results/phase2/predictions/predictions_{A1,C1}_phase2.parquet
and channel_scores_C1.npy. Phase 3 tuned predictions and fusion outputs cannot be read.

Selection for held-out fold f (arm, protocol and FA/h target separately):
  1. remove every row of fold f;
  2. R0-clean: modeling.short_fusion.select_scored over the 48 Phase 2 configurations, with thresholds and
     counts from the selection folds only (the same framework as every candidate);
  3. for each candidate rule: thresholds at QUANTILES of its input score on the selection folds, and
     modeling.events.scan_down on the summed selection-fold counts;
  4. keep candidates with selection-fold overall sensitivity at most 2 points below R0-clean's;
  5. take the highest selection-fold short sensitivity; ties: lower FA/h, higher overall sensitivity, rule order;
  6. if no kept candidate beats R0-clean on short sensitivity, use R0-clean;
  7. freeze the rule and its thresholds at the FA/h ladder, then score fold f once.
Committed Phase 2 A1 and C1 are reported separately for context (their threshold grid pooled all folds).

Primary success (C1, majority, 1 FA/h target, procedure vs R0-clean), all required: short-sensitivity gain >= 3
points with paired 95% CI above 0; realised FA/h <= 1.10; matched-FA/h short gain with lower 95% bound above 0;
lower 95% bound of the overall-sensitivity change >= -2 points. Everything else is descriptive. Bootstrap: 2,000
paired resamples of whole patients, seed 0, without repeating the selection. A positive result is called robust
only if the gain stays above 0 without patient 16 and is non-negative in at least 3 of 5 folds.

Outputs in --out-dir (default results/short_postprocess/): reproduction_check.csv, loss_table.csv, loss_events.csv,
selected.csv, comparison.csv, matched_fa.csv, duration_bins.csv, per_fold.csv, per_patient.csv,
patient_influence.csv, summary.md, run_manifest.json, run.log, checkpoints/.

Safeguards are modeling.short_fusion.ResourceGuard's: start with >= 3 GiB free, stop below 2 GiB free or above
6 GiB swap, no write leaving under 1.5 GiB, stop when another modeling job is active; niced, single-threaded BLAS,
at most 3 workers, 2.5 h limit. Nothing is ever deleted.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import hashlib
import json
import os
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from modeling import short_fusion as sf
from modeling.common import RESULTS_DIR
from modeling.dual_threshold import N_BOOT, SEED, patient_table
from modeling.error_analysis import DURATION_LABELS, duration_bin
from modeling.events import (FA_TARGETS, QUANTILES, PostProcessing, Timeline, event_latencies, events_present,
                             load_all_annotations, postprocess_grid, scan_down)
from modeling.phase1_froc import protocol_timelines
from modeling.phase1_summary import md_table
from modeling.phase2_evaluate import MAX_REALISED_FA, METHOD, comparison_row
from modeling.protocols import (MAJORITY, PROTOCOLS, Protocol, as_scan_counts, build_protocol_timeline,
                                protocol_fold_counts, protocol_metrics)
from modeling.short_postprocess_rules import (CHANNEL_FIRST, FAMILIES, FROZEN_RULES_SHA256, RULE_SETS, SHORT_S, LOSS_CATEGORIES,
                                              Rule, WindowIndex, classify_loss, phase2_rule, rule_from_dict, rule_match,
                                              ruleset_sha256, score_frame, window_index)

LABEL = ("EXPLORATORY patient-cross-fitted evaluation, NOT strictly nested or fully leakage-free "
         "(selection-fold scores come from models that saw the held-out fold)")

PHASE2_DIR = RESULTS_DIR / "phase2"
OUT_DIR = RESULTS_DIR / "short_postprocess"
CHANNEL_SCORES_NAME = "channel_scores_C1.npy"
CHANNEL_SHA256 = "fe875e7ca8dfd6d79e9bcf9baa45020a9befe0f0d0b651b1c9e35ff86eb6941f"
ARMS = ("A1", "C1")
PRIMARY_ARM = "C1"
PRIMARY_TARGET = 1.0
LADDER = tuple(0.25 * 2 ** (i / 4) for i in range(13))     # 0.25 to 2 FA/h, log-spaced; holds 0.5 and 1.0 exactly
MIN_SHORT_GAIN = 0.03
MIN_D_OVERALL = -0.02
EXCLUDED_PATIENT = 16
TOP_K_SHORT = 5
MAX_SECONDS = 2.5 * 3600
MAX_WORKERS = 3
MIN_BIN_EVENTS_FOR_CI = 30
SCOPE_24 = "<24 s"
RESOURCE_INTERVAL_S = 5.0

ALL_PATIENTS, EXCLUDE_EVAL, EXCLUDE_TOP, EXCLUDE_SELECTION = sf.ALL_PATIENTS, sf.EXCLUDE_EVAL, sf.EXCLUDE_TOP, sf.EXCLUDE_SELECTION
PROCEDURE, R0_CLEAN, R0_COMMITTED = "procedure", "R0_clean", "R0_committed"
STAGES = ("gate", "loss", "experiment")


@dataclass(frozen=True)
class Spec:
    """Everything frozen before evaluation; part of each checkpoint's fingerprint."""
    arms: tuple = ARMS
    protocols: tuple = ("majority", "published")
    fa_targets: tuple = tuple(FA_TARGETS)
    ladder: tuple = LADDER
    r0_configs: tuple = tuple(postprocess_grid())
    quantiles: tuple = tuple(QUANTILES.tolist())
    n_boot: int = N_BOOT
    seed: int = SEED
    excluded_patient: int = EXCLUDED_PATIENT
    top_k_short: int = TOP_K_SHORT
    min_short_gain: float = MIN_SHORT_GAIN
    max_realised_fa: float = MAX_REALISED_FA
    min_d_overall: float = MIN_D_OVERALL

    def as_dict(self) -> dict:
        d = dataclasses.asdict(self)
        d["r0_configs"] = [dataclasses.astuple(c) for c in self.r0_configs]
        return d


def as_rule_dict(rule: Rule) -> dict:
    return dataclasses.asdict(rule)


def check_frozen_rules() -> None:
    actual = ruleset_sha256()
    if actual != FROZEN_RULES_SHA256:
        raise SystemExit(f"the rule sets changed: {actual} is not the frozen {FROZEN_RULES_SHA256}")


def check_out_dir(out_dir: Path) -> None:
    """Inside results/, only results/short_postprocess* may be written."""
    out = Path(out_dir).resolve()
    root = RESULTS_DIR.resolve()
    if out == root or (root in out.parents and not out.relative_to(root).parts[0].startswith("short_postprocess")):
        raise SystemExit(f"refusing to write to {out}: only results/short_postprocess* is allowed inside results/")


# ---- loading ------------------------------------------------------------------------

def load_channel_scores(df: pd.DataFrame, phase2_dir: Path = PHASE2_DIR, expected: str | None = CHANNEL_SHA256) -> tuple[np.ndarray, str]:
    """(n_windows, 18) channel scores of C1, row-aligned with `df`; refuses a file with another hash or row order."""
    path = Path(phase2_dir) / "predictions" / CHANNEL_SCORES_NAME
    sha = sf.sha256_file(path)
    if expected is not None and sha != expected:
        raise SystemExit(f"{path} has SHA-256 {sha}, not the Phase 2 file {expected}")
    channels = np.load(path)
    rows = pd.read_parquet(Path(phase2_dir) / "predictions" / f"predictions_C1_{sf.FEATURE_SET_NAME}.parquet",
                           columns=["subject_id", "start_s"])
    if len(rows) != len(channels):
        raise SystemExit("channel scores and C1 predictions differ in length")
    order = np.lexsort((rows.start_s.to_numpy(), rows.subject_id.to_numpy()))      # the order of ensemble.align
    rows, channels = rows.iloc[order], channels[order]
    if len(rows) != len(df) or not (rows.subject_id.to_numpy() == df.subject_id.to_numpy()).all() \
            or not (rows.start_s.to_numpy() == df.start_s.to_numpy()).all():
        raise SystemExit("channel scores are not row-aligned with the aligned A1/C1 frame")
    return channels, sha


# ---- timelines and counts -----------------------------------------------------------

def build_timelines(pred: pd.DataFrame, channels, annotations: dict, protocol: Protocol, sources) -> tuple[dict, pd.DataFrame]:
    """{source: Timeline} and the protocol's reference events (identical for every source)."""
    timelines, events = {}, None
    for source in sorted(set(sources)):
        timelines[source], events = build_protocol_timeline(score_frame(pred, source, channels), annotations, protocol)
    return timelines, events


def short_counts(tl: Timeline, events: pd.DataFrame, m: dict) -> dict:
    evaluable = events_present(tl, len(events)) & (events.evaluable_s.to_numpy() > 0)
    short = evaluable & (events.duration_s.to_numpy() < SHORT_S)
    return {"n_events_short": int(short.sum()), "n_detected_short": int((m["event_detected"] & short).sum())}


def rule_curve(tl: Timeline, events: pd.DataFrame, rule: Rule, thresholds, protocol: Protocol, index: WindowIndex | None = None) -> pd.DataFrame:
    """Counts summed over the folds of `tl`, one row per threshold."""
    index = window_index(tl) if index is None else index
    rows = []
    for t in thresholds:
        m = rule_match(tl, rule, float(t), len(events), index)
        rows.append({"threshold": float(t), **protocol_fold_counts(tl, events, m).sum().to_dict(), **short_counts(tl, events, m)})
    return pd.DataFrame(rows)


def threshold_grid(tl: Timeline, quantiles) -> np.ndarray:
    return np.unique(np.quantile(tl.score[tl.evaluable], np.asarray(quantiles)))


def curve_point(curve: pd.DataFrame, protocol: Protocol, target: float) -> dict:
    """The scan_down row at this FA/h target, with short sensitivity."""
    p = scan_down(as_scan_counts(curve, protocol), target)
    n_short = float(curve.n_events_short.max())
    detected_short = float(p.get("n_detected_short", 0.0))
    return {"threshold": float(p["threshold"]), "sensitivity": float(p["sensitivity"]), "fa_per_h": float(p["fa_per_h"]),
            "short_sensitivity": detected_short / n_short if n_short else 0.0}


# ---- selection ----------------------------------------------------------------------

def _entry(rule: Rule, point: dict, curve: pd.DataFrame, protocol: Protocol, ladder) -> dict:
    return {"rule": as_rule_dict(rule), **point, "ladder": [curve_point(curve, protocol, t)["threshold"] for t in ladder]}


def choose_rule(candidates: list[tuple[int, Rule, dict]], reference: dict, min_d_overall: float):
    """(rule, point) of the best candidate, or None to fall back on the reference (module doc, steps 4-6)."""
    kept = [c for c in candidates if c[2]["sensitivity"] >= reference["sensitivity"] + min_d_overall - 1e-12]
    if not kept:
        return None
    best = min(kept, key=lambda c: (-c[2]["short_sensitivity"], c[2]["fa_per_h"], -c[2]["sensitivity"], c[0]))
    return best if best[2]["short_sensitivity"] > reference["short_sensitivity"] else None


def select_outer(pred: pd.DataFrame, channels, annotations: dict, protocol: Protocol, outer: int, rules, spec: Spec) -> dict:
    """{target: choices} for held-out fold `outer`. Its rows are removed before anything else happens."""
    keep = pred.fold.to_numpy() != outer
    selection = pred[keep].reset_index(drop=True)
    selection_channels = None if channels is None else np.asarray(channels)[keep]
    r0 = sf.select_scored(selection, annotations, protocol, outer, spec.r0_configs, spec.fa_targets)

    r0_rules = {t: phase2_rule(sf.as_config(r0[str(t)]["config"])) for t in spec.fa_targets}
    sources = {r.source for r in rules} | {r.source for r in r0_rules.values()}
    timelines, events = build_timelines(selection, selection_channels, annotations, protocol, sources)
    indexes = {s: window_index(tl) for s, tl in timelines.items()}
    curves: dict = {}

    def curve_of(rule: Rule) -> pd.DataFrame:
        key = dataclasses.replace(rule, rule_id="")
        if key not in curves:
            tl = timelines[rule.source]
            curves[key] = rule_curve(tl, events, rule, threshold_grid(tl, spec.quantiles), protocol, indexes[rule.source])
        return curves[key]

    out = {}
    for target in spec.fa_targets:
        r0_rule = r0_rules[target]
        r0_curve = curve_of(r0_rule)
        r0_point = curve_point(r0_curve, protocol, target)
        chosen = r0[str(target)]
        if not (np.isclose(r0_point["threshold"], chosen["threshold"]) or r0_point["threshold"] == chosen["threshold"]) \
                or not np.isclose(r0_point["sensitivity"], chosen["other_sensitivity"]):
            raise ValueError(f"R0 curve disagrees with select_scored at fold {outer}, target {target}")
        points = [(i, r, curve_point(curve_of(r), protocol, target)) for i, r in enumerate(rules)]
        reference = _entry(r0_rule, r0_point, r0_curve, protocol, spec.ladder)

        def choice(candidates) -> dict:
            best = choose_rule(candidates, r0_point, spec.min_d_overall)
            if best is None:
                return {**reference, "fallback": True}
            return {**_entry(best[1], best[2], curve_of(best[1]), protocol, spec.ladder), "fallback": False}

        out[str(target)] = {"r0_clean": reference, "procedure": choice(points),
                            "families": {f: choice([c for c in points if c[1].family == f])
                                         for f in FAMILIES if any(r.family == f for r in rules)},
                            "rules": {r.rule_id: _entry(r, p, curve_of(r), protocol, spec.ladder) for _, r, p in points}}
    return out


# ---- held-out evaluation ------------------------------------------------------------

def _patient_frame(tl: Timeline, events: pd.DataFrame, m: dict, protocol: Protocol, fold: int, name: str, threshold: float) -> pd.DataFrame:
    """modeling.phase1_patients.patient_rows() for one fold and any rule."""
    subjects = np.unique(tl.subject_id)
    seconds = pd.DataFrame({"subject_id": tl.subject_id, "evaluable": tl.evaluable, "agreed": tl.evaluable & ~tl.ambiguous})
    hours = seconds.groupby("subject_id")[["evaluable", "agreed"]].sum().reindex(subjects) / 3600
    fa = m["det_n_events"] == 0
    det = pd.DataFrame({"subject_id": tl.subject_id[m["det_start"]], "strict": fa, "lenient": fa & ~m["det_ambiguous"]})
    det = det.groupby("subject_id")[["strict", "lenient"]].sum().reindex(subjects, fill_value=0)
    ev = events[(events.fold == fold) & (events.evaluable_s > 0)].assign(
        detected=lambda e: m["event_detected"][e.index], latency_s=lambda e: np.maximum(0, m["event_alarm_s"][e.index] - e.start_s))
    n_events = ev.groupby("subject_id").size().reindex(subjects, fill_value=0)
    n_detected = ev.groupby("subject_id").detected.sum().reindex(subjects, fill_value=0)
    latency = ev[ev.detected].groupby("subject_id").latency_s.median().reindex(subjects)
    return pd.DataFrame({"subject_id": subjects, "fold": fold, "config": name, "threshold": threshold, "hours": hours.evaluable.to_numpy(),
                         "hours_agreed": hours.agreed.to_numpy(), "n_events": n_events.to_numpy(),
                         "n_detected": n_detected.to_numpy().astype(int), "n_false_alarms": det.strict.to_numpy().astype(int),
                         "n_false_alarms_lenient": det.lenient.to_numpy().astype(int), "latency_median_s": latency.to_numpy()})


def rule_tables(timelines: dict, events: pd.DataFrame, assignment: dict, protocol: Protocol) -> dict:
    """modeling.short_fusion.timeline_tables() when fold f uses assignment[f] = (rule, threshold)."""
    counts, latencies, event_parts, patient_parts = [], [], [], []
    for fold, (rule, threshold) in assignment.items():
        tl = timelines[rule.source].subset(timelines[rule.source].fold == fold)
        m = rule_match(tl, rule, threshold, len(events))
        counts.append(protocol_fold_counts(tl, events, m))
        latencies.append(event_latencies(events, m, events_present(tl, len(events))))
        ids = events.index[(events.fold == fold) & (events.evaluable_s > 0)]
        e = events.loc[ids, ["subject_id", "fold", "start_s", "duration_s"]].copy()
        e["detected"] = m["event_detected"][ids]
        e["latency_s"] = np.maximum(0, m["event_alarm_s"][ids] - e.start_s)
        event_parts.append(e)
        patient_parts.append(_patient_frame(tl, events, m, protocol, fold, rule.rule_id, threshold))
    patients = pd.concat(patient_parts, ignore_index=True)
    patients["n_missed"] = patients.n_events - patients.n_detected
    patients["sensitivity"] = patients.n_detected / patients.n_events.where(patients.n_events > 0)
    patients["n_false_alarms_protocol"] = patients.n_false_alarms_lenient if protocol.fa_lenient else patients.n_false_alarms
    patients["hours_protocol"] = patients.hours_agreed if protocol.hours_agreed else patients.hours
    ev = pd.concat(event_parts).rename_axis("event_row").reset_index()
    latency = np.concatenate(latencies)
    pooled = {**protocol_metrics(pd.concat(counts), protocol), "latency_median_s": float(np.median(latency)) if len(latency) else np.nan}
    table = patient_table(ev, patients[["subject_id", "n_false_alarms_protocol", "hours_protocol"]])
    return {"pooled": pooled, "table": table, "events": ev, "patients": patients}


def ladder_curve(timelines: dict, events: pd.DataFrame, entries: dict, protocol: Protocol, subjects: np.ndarray, n_rungs: int) -> sf.Curve:
    """Per-patient counts at each ladder rung. Step -i is rung i, so higher steps are stricter, as in short_fusion."""
    def matches(step):
        for fold, (rule, ladder) in entries.items():
            tl = timelines[rule.source].subset(timelines[rule.source].fold == fold)
            yield tl, rule_match(tl, rule, ladder[-step], len(events))
    return sf.build_curve([-i for i in range(n_rungs)], matches, subjects, protocol, events)


def matched_rows(curves: dict, reference: str, operating_step: int, target: float, n_boot: int, seed: int) -> list[dict]:
    """Sensitivity of each method against `reference` at matched FA/h, interpolated inside every paired resample."""
    methods = [m for m in curves if m != reference]
    idx = sf.bootstrap_indices(curves[reference].detected.shape[1], n_boot, seed)

    def realised(curve: sf.Curve, pooled: dict) -> float:
        return float(pooled["fa"][np.flatnonzero(curve.steps == operating_step)[0]])

    def read(pooled: dict, fa: float) -> tuple[float, float]:
        return (sf.interpolate_sensitivity(pooled["fa"], pooled["sensitivity"], fa), sf.interpolate_sensitivity(pooled["fa"], pooled["short"], fa))

    def points(method: str, ix=None) -> dict:
        a, r = sf._pooled_curve(curves[method], ix), sf._pooled_curve(curves[reference], ix)
        lowest = min(realised(curves[method], a), realised(curves[reference], r))
        return {name: {"fa_value": fa, "method": read(a, fa), "reference": read(r, fa)}
                for name, fa in (("lowest_realised", lowest), ("1", 1.0), ("0.5", 0.5))}

    rows = []
    for method in methods:
        observed = points(method)
        resampled = [points(method, row) for row in idx]
        for name, obs in observed.items():
            row = {"fa_point": name, "fa_value": obs["fa_value"], "fa_target": target, "method": method, "reference": reference,
                   "sensitivity_method": obs["method"][0], "sensitivity_ref": obs["reference"][0],
                   "sensitivity_short_method": obs["method"][1], "sensitivity_short_ref": obs["reference"][1]}
            for i, label in enumerate(("d_sensitivity", "d_sensitivity_short")):
                v = np.array([b[name]["method"][i] - b[name]["reference"][i] for b in resampled])
                valid = np.isfinite(v)
                lo, hi = np.percentile(v[valid], [2.5, 97.5]) if valid.any() else (np.nan, np.nan)
                row.update({label: obs["method"][i] - obs["reference"][i], f"{label}_ci_low": float(lo), f"{label}_ci_high": float(hi),
                            f"{label}_n_valid_boot": int(valid.sum())})
            rows.append(row)
    return rows


def primary_success(short_gain: float, short_ci_low: float, realised_fa: float, matched_short_ci_low: float, overall_ci_low: float,
                    spec: Spec) -> bool:
    return bool(short_gain >= spec.min_short_gain - 1e-12 and short_ci_low > 0 and realised_fa <= spec.max_realised_fa
                and matched_short_ci_low > 0 and overall_ci_low >= spec.min_d_overall)


def robust_label(gain_without_patient: float, fold_gains) -> str:
    """Reported beside a positive result; it never changes pass or fail."""
    return "robust" if gain_without_patient > 0 and int(np.sum(np.asarray(fold_gains) >= 0)) >= 3 else "fragile"


def _scope_masks(duration: np.ndarray) -> list[tuple[str, np.ndarray]]:
    bins = np.asarray(duration_bin(duration), dtype=object)
    return [("all", np.ones(len(duration), bool)), ("<60 s", duration < SHORT_S), (SCOPE_24, duration < 24), (">=60 s", duration >= SHORT_S),
            *((label, bins == label) for label in DURATION_LABELS)]


def duration_table(tables: dict, spec: Spec, reference: str) -> list[dict]:
    """Per method and duration scope: counts, change from `reference`, latency; paired CIs only where n >= 30."""
    base = tables[reference]["events"].set_index("event_row").sort_index()
    subjects = np.sort(tables[reference]["table"].subject_id.to_numpy())
    idx = sf.bootstrap_indices(len(subjects), spec.n_boot, spec.seed)
    pos = np.searchsorted(subjects, base.subject_id.to_numpy())
    rows = []
    for method, t in tables.items():
        e = t["events"].set_index("event_row").loc[base.index]
        det, det_ref = e.detected.to_numpy(bool), base.detected.to_numpy(bool)
        latency = e.latency_s.to_numpy(float)
        for scope, mask in _scope_masks(base.duration_s.to_numpy()):
            n_total = int(mask.sum())
            d, d_ref = int((det & mask).sum()), int((det_ref & mask).sum())
            lo, hi = np.nan, np.nan
            enough = n_total >= MIN_BIN_EVENTS_FOR_CI
            if enough and method != reference:
                n = np.bincount(pos[mask], minlength=len(subjects)).astype(float)
                x, x_ref = (np.bincount(pos[mask & a], minlength=len(subjects)).astype(float) for a in (det, det_ref))
                with np.errstate(invalid="ignore", divide="ignore"):
                    delta = (x[idx].sum(1) - x_ref[idx].sum(1)) / n[idx].sum(1)
                if np.isfinite(delta).any():
                    lo, hi = np.nanpercentile(delta, [2.5, 97.5])
            detected_latency = latency[det & mask]
            rows.append({"method": method, "reference": reference, "scope": scope, "n_events": n_total, "n_detected": d,
                         "sensitivity": d / n_total if n_total else np.nan, "n_detected_ref": d_ref,
                         "d_sensitivity": (d - d_ref) / n_total if n_total else np.nan, "d_sensitivity_ci_low": float(lo),
                         "d_sensitivity_ci_high": float(hi), "latency_median_s": float(np.median(detected_latency)) if len(detected_latency) else np.nan,
                         "counts_only": not enough})
    return rows


def fold_rows(method: str, t: dict, reference: dict, assignment: dict, fallback: dict | None) -> list[dict]:
    """One row per fold, with the change from the reference and the pooled change leaving that fold out."""
    ev, ref = t["events"].set_index("event_row"), reference["events"].set_index("event_row")
    p, q = t["patients"].set_index("subject_id"), reference["patients"].set_index("subject_id")
    short = ev.duration_s < SHORT_S
    ref_detected = ref.detected.reindex(ev.index).to_numpy(bool)

    def rate(mask, detected):
        return float(detected[mask].sum() / mask.sum()) if mask.sum() else np.nan

    rows = []
    for fold, (rule, threshold) in assignment.items():
        in_fold = (ev.fold == fold).to_numpy()
        short_in = in_fold & short.to_numpy()
        pf, qf = p[p.fold == fold], q[q.fold == fold]
        out_short = ~in_fold & short.to_numpy()
        rows.append({"method": method, "fold": fold, "rule": rule.rule_id, "threshold": threshold,
                     "fallback_to_r0": None if fallback is None else fallback[fold], "n_events": int(in_fold.sum()),
                     "n_events_short": int(short_in.sum()), "n_detected": int(ev.detected.to_numpy()[in_fold].sum()),
                     "n_detected_short": int(ev.detected.to_numpy()[short_in].sum()),
                     "sensitivity_short": rate(short_in, ev.detected.to_numpy(bool)),
                     "d_sensitivity_short": rate(short_in, ev.detected.to_numpy(bool)) - rate(short_in, ref_detected),
                     "d_sensitivity": rate(in_fold, ev.detected.to_numpy(bool)) - rate(in_fold, ref_detected),
                     "fa_per_h": pf.n_false_alarms_protocol.sum() / pf.hours_protocol.sum(),
                     "fa_per_h_ref": qf.n_false_alarms_protocol.sum() / qf.hours_protocol.sum(),
                     "leave_fold_out_d_short": rate(out_short, ev.detected.to_numpy(bool)) - rate(out_short, ref_detected)})
    return rows


def compare(name: str, family: str, a: dict, r: dict, reference: str, arm: str, protocol: str, target: float, analysis: str, spec: Spec,
            excluded=()) -> dict:
    row = comparison_row(name, reference, False, protocol, target, a, r, spec.n_boot)
    row.update(data_arm=arm, family=family, analysis=analysis, n_patients=len(a["table"]), excluded_patients=" ".join(map(str, excluded)),
               post_hoc=analysis != ALL_PATIENTS, stage=LABEL, d_sensitivity_short=row["sensitivity_short_arm"] - row["sensitivity_short_ref"])
    row["success"] = None
    return row


# ---- reproduction gate --------------------------------------------------------------

def committed_rule_assignment(committed: dict, arm: str, protocol: str, target: float) -> dict:
    return {f: (phase2_rule(cfg), t) for f, (cfg, t) in committed[arm][protocol][target].items()}


def harness_check(df: pd.DataFrame, channels: np.ndarray, annotations: dict, spec: Spec, phase2_dir: Path) -> list[dict]:
    """The committed Phase 2 operating points through this harness, against Phase 2's own metrics and tables."""
    committed_metrics = pd.read_csv(Path(phase2_dir) / "comparison.csv")
    committed = sf.load_committed(phase2_dir, spec)
    rows = []

    def add(kind, arm, protocol, target, field, actual, expected, passed):
        rows.append({"kind": kind, "arm": arm, "protocol": protocol, "fa_target": target, "method": METHOD, "fold": "all", "field": field,
                     "actual": actual, "expected": expected, "passed": bool(passed)})

    for arm in spec.arms:
        pred = sf.margin_frame(df, arm)
        for name in spec.protocols:
            protocol = PROTOCOLS[name]
            for target in spec.fa_targets:
                by_fold = committed[arm][name][target]
                timelines, events = protocol_timelines(pred, annotations, protocol, {c.smooth for c, _ in by_fold.values()})
                sources = {("smooth", k): tl for k, tl in timelines.items()}
                mine = rule_tables(sources, events, committed_rule_assignment(committed, arm, name, target), protocol)
                metric = comparison_row(arm, "same", False, name, target, mine, mine, n_boot=1)
                ref = committed_metrics[(committed_metrics.arm == arm) & (committed_metrics.reference == "A0") & (committed_metrics.protocol == name)
                                        & np.isclose(committed_metrics.fa_target, target)]
                if len(ref) != 1:
                    add("harness_metric", arm, name, target, "row_present", len(ref), 1, False)
                    continue
                for field in sf.GATE_METRICS:
                    add("harness_metric", arm, name, target, field, metric[field], ref.iloc[0][field], sf._same_value(metric[field], ref.iloc[0][field]))
                theirs = sf.timeline_tables(timelines, events, by_fold, protocol)
                columns = ["n_events", "n_detected", "n_events_short", "n_detected_short", "n_false_alarms_protocol", "hours_protocol"]
                a = mine["table"].sort_values("subject_id")[["subject_id", *columns]].to_numpy(float)
                b = theirs["table"].sort_values("subject_id")[["subject_id", *columns]].to_numpy(float)
                difference = float(np.abs(a - b).max()) if a.shape == b.shape else np.inf
                add("harness_patient_table", arm, name, target, "max_abs_difference", difference, 0.0, difference == 0)
                events_same = mine["events"].sort_values("event_row")[["event_row", "detected", "latency_s"]].reset_index(drop=True) \
                    .equals(theirs["events"].sort_values("event_row")[["event_row", "detected", "latency_s"]].reset_index(drop=True))
                add("harness_event_table", arm, name, target, "identical", events_same, True, events_same)

    c1 = df[sf.KEY_COLUMNS].assign(score=df["C1"].to_numpy(float))
    eligible = c1.eligible.to_numpy(bool)
    scored = np.isfinite(channels)

    def add_channel(field, actual, expected, passed):
        rows.append({"kind": "channel", "arm": "C1", "protocol": "", "fa_target": np.nan, "method": "", "fold": "all", "field": field,
                     "actual": actual, "expected": expected, "passed": bool(passed)})

    missing = int((eligible & ~scored.any(axis=1)).sum())
    extra = int((~eligible & scored.any(axis=1)).sum())
    add_channel("eligible_windows_without_channel_score", missing, 0, missing == 0)
    add_channel("ineligible_windows_with_channel_score", extra, 0, extra == 0)
    maximum = np.where(scored, channels, -np.inf).max(axis=1)
    difference = float(np.abs(maximum[eligible] - c1.score.to_numpy(float)[eligible]).max())
    add_channel("max_abs_difference_max_over_channels_vs_C1", difference, 0.0, difference == 0)
    first = score_frame(c1, ("channel", 1), channels)
    original = c1.sort_values(["subject_id", "start_s"])
    difference = float(np.abs(first.score.to_numpy(float) - original.score.to_numpy(float))[eligible[original.index]].max())
    add_channel("max_abs_difference_channel_first_k1_vs_C1", difference, 0.0, difference == 0)
    add_channel("rows", len(channels), len(df), len(channels) == len(df))
    return rows


def reproduction_gate(df: pd.DataFrame, channels: np.ndarray, annotations: dict, spec: Spec, phase2_dir: Path, n_jobs: int = 2,
                      phase2_spec: sf.Spec | None = None) -> pd.DataFrame:
    """Phase 2 again through modeling.short_fusion's exact gate, then through this harness. Every value must match."""
    phase2 = sf.reproduction_gate(df, annotations, phase2_spec or sf.Spec(), phase2_dir, min(n_jobs, 2))
    return pd.concat([phase2, pd.DataFrame(harness_check(df, channels, annotations, spec, phase2_dir))], ignore_index=True)


# ---- loss stage ---------------------------------------------------------------------

def loss_stage(df: pd.DataFrame, annotations: dict, spec: Spec, phase2_dir: Path, guard: sf.ResourceGuard) -> dict:
    """Loss classification at the committed Phase 2 operating points. Descriptive: nothing is chosen."""
    committed = sf.load_committed(phase2_dir, spec)
    event_rows = []
    for arm in spec.arms:
        pred = sf.margin_frame(df, arm)
        for name in spec.protocols:
            protocol = PROTOCOLS[name]
            for target in spec.fa_targets:
                guard.check()
                by_fold = committed[arm][name][target]
                timelines, events = protocol_timelines(pred, annotations, protocol, {1} | {c.smooth for c, _ in by_fold.values()})
                for fold, (cfg, threshold) in by_fold.items():
                    raw = timelines[1].subset(timelines[1].fold == fold)
                    smoothed = timelines[cfg.smooth].subset(timelines[cfg.smooth].fold == fold)
                    event_rows.append(classify_loss(raw, smoothed, events, cfg, threshold).assign(arm=arm, protocol=name, fa_target=target))
    detail = pd.concat(event_rows, ignore_index=True).assign(stage=LABEL)
    return {"loss_events.csv": detail, "loss_table.csv": loss_table(detail)}


def loss_table(detail: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (arm, protocol, target), g in detail.groupby(["arm", "protocol", "fa_target"], sort=True):
        for scope, mask in _scope_masks(g.duration_s.to_numpy()):
            part = g[mask]
            missed = int((part.category != "detected").sum())
            for category in LOSS_CATEGORIES:
                chosen = part[part.category == category]
                rows.append({"arm": arm, "protocol": protocol, "fa_target": target, "scope": scope, "category": category, "n_events": len(chosen),
                             "share_of_events": len(chosen) / len(part) if len(part) else np.nan,
                             "share_of_missed": len(chosen) / missed if category != "detected" and missed else np.nan,
                             "late_run_kept": int(chosen.late_run_kept.sum()), "late_false_alarm": int(chosen.late_false_alarm.sum()),
                             "chain_rescue_possible": int(chosen.chain_rescue_possible.sum()),
                             "raw_ge_p99": int((chosen.raw_band == ">= p99").sum()), "raw_p90_p99": int((chosen.raw_band == "p90-p99").sum()),
                             "raw_lt_p90": int((chosen.raw_band == "< p90").sum()), "stage": LABEL})
    return pd.DataFrame(rows)


# ---- tasks and checkpoints ----------------------------------------------------------

@dataclass(frozen=True)
class Task:
    arm: str
    protocol: str
    outer: int
    analysis: str = ALL_PATIENTS

    @property
    def name(self) -> str:
        return f"{self.analysis}__{self.arm}__{self.protocol}__outer{self.outer}"


def task_list(spec: Spec, folds) -> list[Task]:
    """The primary arm first, so the projection reflects its larger rule set early."""
    outer = [int(f) for f in folds]
    arms = sorted(spec.arms, key=lambda a: a != PRIMARY_ARM)
    tasks = [Task(a, p, f) for f in outer for a in arms for p in spec.protocols]
    tasks += [Task(a, MAJORITY.name, f, EXCLUDE_SELECTION) for f in outer for a in arms if MAJORITY.name in spec.protocols]
    return tasks


def arm_inputs(df: pd.DataFrame, channels: np.ndarray, arm: str, excluded=None) -> tuple[pd.DataFrame, np.ndarray | None]:
    keep = np.ones(len(df), bool) if excluded is None else df.subject_id.to_numpy() != excluded
    pred = sf.margin_frame(df[keep].reset_index(drop=True), arm)
    return pred, (np.asarray(channels)[keep] if arm == PRIMARY_ARM else None)


def run_task(task: Task, df: pd.DataFrame, channels: np.ndarray, annotations: dict, spec: Spec) -> dict:
    excluded = spec.excluded_patient if task.analysis == EXCLUDE_SELECTION else None
    pred, arm_channels = arm_inputs(df, channels, task.arm, excluded)
    return select_outer(pred, arm_channels, annotations, PROTOCOLS[task.protocol], task.outer, RULE_SETS[task.arm], spec)


def fingerprint(spec: Spec, input_hashes: dict, source_hashes: dict) -> str:
    text = json.dumps({"spec": spec.as_dict(), "inputs": input_hashes, "source": source_hashes, "rules": ruleset_sha256()}, sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()


# ---- final tables -------------------------------------------------------------------

def method_assignments(results: dict, arm: str, protocol: str, target: float, folds, analysis: str = ALL_PATIENTS) -> tuple[dict, dict, dict]:
    """(assignments, ladders, fallbacks), each {method: {fold: ...}}, for every method of this arm."""
    assignments, ladders, fallbacks = {}, {}, {}

    def put(method: str, fold: int, entry: dict) -> None:
        rule = rule_from_dict(entry["rule"])
        assignments.setdefault(method, {})[fold] = (rule, float(entry["threshold"]))
        ladders.setdefault(method, {})[fold] = (rule, [float(x) for x in entry["ladder"]])
        fallbacks.setdefault(method, {})[fold] = bool(entry.get("fallback", False))

    for fold in folds:
        chosen = results[Task(arm, protocol, fold, analysis).name][str(target)]
        put(R0_CLEAN, fold, chosen["r0_clean"])
        put(PROCEDURE, fold, chosen["procedure"])
        for family, entry in chosen["families"].items():
            put(f"family_{family}", fold, entry)
        for rule_id, entry in chosen["rules"].items():
            put(rule_id, fold, entry)
    return assignments, ladders, fallbacks


def _family_of(method: str, rules) -> str:
    if method.startswith("family_"):
        return method.removeprefix("family_")
    return next((r.family for r in rules if r.rule_id == method), "selected" if method == PROCEDURE else "phase2")


def selected_rows(results: dict, spec: Spec, folds) -> list[dict]:
    rows = []
    for task in task_list(spec, folds):
        for target, chosen in results[task.name].items():
            base = {"arm": task.arm, "protocol": task.protocol, "fold": task.outer, "analysis": task.analysis, "fa_target": float(target), "stage": LABEL}
            entries = {R0_CLEAN: chosen["r0_clean"], PROCEDURE: chosen["procedure"], **{f"family_{f}": e for f, e in chosen["families"].items()},
                       **chosen["rules"]}
            for method, e in entries.items():
                rows.append({**base, "method": method, "rule": e["rule"]["rule_id"], "family": e["rule"]["family"], "threshold": e["threshold"],
                             "selection_sensitivity": e["sensitivity"], "selection_short_sensitivity": e["short_sensitivity"],
                             "selection_fa_per_h": e["fa_per_h"], "fallback_to_r0": e.get("fallback")})
    return rows


def final_tables(df: pd.DataFrame, channels: np.ndarray, annotations: dict, results: dict, committed: dict, spec: Spec, guard: sf.ResourceGuard) -> dict:
    """Every table from the finished selections. Nothing is chosen here."""
    folds = sorted(int(f) for f in df.fold.unique())
    subjects = np.sort(df.subject_id.unique())
    comparison, duration, matched, per_patient, per_fold, influence = [], [], [], [], [], []
    for name in spec.protocols:
        protocol = PROTOCOLS[name]
        for target in spec.fa_targets:
            step = -int(np.flatnonzero(np.isclose(spec.ladder, target))[0])
            for arm in spec.arms:
                guard.check()
                key = {"data_arm": arm, "protocol": name, "fa_target": target, "stage": LABEL}
                pred, arm_channels = arm_inputs(df, channels, arm)
                assignments, ladders, fallbacks = method_assignments(results, arm, name, target, folds)
                committed_assignment = committed_rule_assignment(committed, arm, name, target)
                sources = {r.source for a in (*assignments.values(), committed_assignment) for r, _ in a.values()}
                timelines, events = build_timelines(pred, arm_channels, annotations, protocol, sources)
                tables = {m: rule_tables(timelines, events, a, protocol) for m, a in assignments.items()}
                tables[R0_COMMITTED] = rule_tables(timelines, events, committed_assignment, protocol)
                assignments[R0_COMMITTED] = committed_assignment
                reference = tables[R0_CLEAN]
                rules = RULE_SETS[arm]

                for method, t in tables.items():
                    if method != R0_CLEAN:
                        comparison.append(compare(method, _family_of(method, rules), t, reference, R0_CLEAN, arm, name, target, ALL_PATIENTS, spec))
                    influence += [{**key, "method": method, "reference": R0_CLEAN, **r}
                                  for r in sf.influence_rows(t, reference)] if method in (PROCEDURE,) else []
                    per_patient.append(sf.per_patient_frame(t, reference, {**key, "method": method}))
                    per_fold += [{**key, **r} for r in fold_rows(method, t, reference, assignments[method], fallbacks.get(method))]

                top = (reference["table"].sort_values(["n_events_short", "subject_id"], ascending=[False, True])
                       .head(spec.top_k_short).subject_id.astype(int).tolist())
                for analysis, excluded in ((EXCLUDE_EVAL, [spec.excluded_patient]), (EXCLUDE_TOP, top)):
                    for method in (PROCEDURE, R0_COMMITTED):
                        comparison.append(compare(method, _family_of(method, rules), sf.restrict(tables[method], excluded), sf.restrict(reference, excluded),
                                                  R0_CLEAN, arm, name, target, analysis, spec, excluded))
                duration += [{**key, **r} for r in duration_table(tables, spec, R0_CLEAN)]

                curve_methods = [PROCEDURE, R0_CLEAN, *(m for m in tables if m.startswith("family_"))]
                curves = {m: ladder_curve(timelines, events, ladders[m], protocol, subjects, len(spec.ladder)) for m in curve_methods}
                matched += [{**key, **r} for r in matched_rows(curves, R0_CLEAN, step, target, spec.n_boot, spec.seed)]

    comparison += selection_exclusion_rows(df, channels, annotations, results, spec, folds)
    return {"comparison.csv": pd.DataFrame(comparison), "matched_fa.csv": pd.DataFrame(matched), "duration_bins.csv": pd.DataFrame(duration),
            "per_fold.csv": pd.DataFrame(per_fold), "per_patient.csv": pd.concat(per_patient, ignore_index=True),
            "patient_influence.csv": pd.DataFrame(influence), "selected.csv": pd.DataFrame(selected_rows(results, spec, folds))}


def selection_exclusion_rows(df: pd.DataFrame, channels: np.ndarray, annotations: dict, results: dict, spec: Spec, folds) -> list[dict]:
    """The procedure against R0-clean with the excluded patient removed from selection and from evaluation (majority)."""
    rows = []
    if MAJORITY.name not in spec.protocols:
        return rows
    for arm in spec.arms:
        pred, arm_channels = arm_inputs(df, channels, arm, spec.excluded_patient)
        for target in spec.fa_targets:
            assignments, _, _ = method_assignments(results, arm, MAJORITY.name, target, folds, EXCLUDE_SELECTION)
            sources = {r.source for m in (PROCEDURE, R0_CLEAN) for r, _ in assignments[m].values()}
            timelines, events = build_timelines(pred, arm_channels, annotations, MAJORITY, sources)
            a = rule_tables(timelines, events, assignments[PROCEDURE], MAJORITY)
            r = rule_tables(timelines, events, assignments[R0_CLEAN], MAJORITY)
            rows.append(compare(PROCEDURE, "selected", a, r, R0_CLEAN, arm, MAJORITY.name, target, EXCLUDE_SELECTION, spec, [spec.excluded_patient]))
    return rows


def add_primary_verdict(tables: dict, spec: Spec) -> dict:
    """Marks the primary row of comparison.csv and sets its success and robustness columns."""
    comparison, matched, per_fold = tables["comparison.csv"], tables["matched_fa.csv"], tables["per_fold.csv"]
    comparison["primary"] = (comparison.arm == PROCEDURE) & (comparison.data_arm == PRIMARY_ARM) & (comparison.protocol == MAJORITY.name) \
        & np.isclose(comparison.fa_target, PRIMARY_TARGET) & (comparison.analysis == ALL_PATIENTS)
    comparison["robustness"] = None
    comparison["success"] = comparison["success"].astype(object)
    comparison["d_short_matched_ci_low"] = np.nan
    rows = comparison.index[comparison.primary]
    if len(rows) != 1:
        raise ValueError("expected exactly one primary row")
    i = rows[0]
    row = comparison.loc[i]
    m = matched[(matched.method == PROCEDURE) & (matched.data_arm == PRIMARY_ARM) & (matched.protocol == MAJORITY.name)
                & np.isclose(matched.fa_target, PRIMARY_TARGET) & (matched.fa_point == "lowest_realised")]
    comparison.at[i, "d_short_matched_ci_low"] = float(m.d_sensitivity_short_ci_low.iloc[0])
    comparison.at[i, "success"] = primary_success(float(row.d_sensitivity_short), float(row.d_sensitivity_short_ci_low), float(row.fa_per_h_arm),
                                                  float(m.d_sensitivity_short_ci_low.iloc[0]), float(row.d_sensitivity_ci_low), spec)
    without = comparison[(comparison.arm == PROCEDURE) & (comparison.data_arm == PRIMARY_ARM) & (comparison.protocol == MAJORITY.name)
                         & np.isclose(comparison.fa_target, PRIMARY_TARGET) & (comparison.analysis == EXCLUDE_EVAL)]
    folds = per_fold[(per_fold.method == PROCEDURE) & (per_fold.data_arm == PRIMARY_ARM) & (per_fold.protocol == MAJORITY.name)
                     & np.isclose(per_fold.fa_target, PRIMARY_TARGET)]
    comparison.at[i, "robustness"] = robust_label(float(without.d_sensitivity_short.iloc[0]), folds.d_sensitivity_short.to_numpy())
    return tables


def summary_text(comparison: pd.DataFrame) -> str:
    primary = comparison[comparison.primary == True]                          # noqa: E712
    verdict = "not met" if not bool(primary.success.iloc[0]) else f"met ({primary.robustness.iloc[0]})"
    show = ["arm", "family", "data_arm", "protocol", "fa_target", "analysis", "sensitivity_arm", "sensitivity_ref", "d_sensitivity_ci_low",
            "sensitivity_short_arm", "sensitivity_short_ref", "d_sensitivity_short_ci_low", "d_sensitivity_short_ci_high", "fa_per_h_arm",
            "fa_per_h_ref", "primary", "success", "robustness"]
    return (f"# Short-seizure postprocessing\n\n**{LABEL}.**\n\nPrimary rule (procedure vs R0-clean, C1, majority, 1 FA/h target): **{verdict}**.\n\n"
            "Every other row is descriptive, and patient-exclusion analyses are post hoc.\n\n" + md_table(comparison[show]) + "\n")


# ---- the run ------------------------------------------------------------------------

class GateFailed(SystemExit):
    pass


class ResourceMeter:
    """Samples free disk, swap and the resident memory of this process tree."""

    def __init__(self, guard: sf.ResourceGuard, interval: float = RESOURCE_INTERVAL_S):
        self.guard, self.interval = guard, interval
        self.min_free, self.peak_swap, self.peak_rss, self.started = np.inf, 0, 0, time.time()
        self._done = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def tree_rss(self) -> int:
        out = subprocess.run(["ps", "-axo", "pid=,ppid=,rss="], capture_output=True, text=True, check=True).stdout
        rows = [[int(x) for x in line.split()] for line in out.splitlines() if len(line.split()) == 3]
        children: dict = {}
        for pid, parent, rss in rows:
            children.setdefault(parent, []).append((pid, rss))
        own = {pid: rss for pid, _, rss in rows}
        total, stack = own.get(os.getpid(), 0), [os.getpid()]
        while stack:
            for pid, rss in children.get(stack.pop(), []):
                total += rss
                stack.append(pid)
        return total * 1024

    def sample(self) -> None:
        with contextlib.suppress(Exception):
            self.min_free = min(self.min_free, self.guard.free_bytes())
            self.peak_swap = max(self.peak_swap, self.guard.swap_bytes())
            self.peak_rss = max(self.peak_rss, self.tree_rss())

    def _run(self) -> None:
        while not self._done.wait(self.interval):
            self.sample()

    def __enter__(self):
        self.sample()
        self._thread.start()
        return self

    def __exit__(self, *_):
        self._done.set()
        self._thread.join(timeout=self.interval + 1)
        self.sample()

    def as_dict(self) -> dict:
        return {"elapsed_s": round(time.time() - self.started, 1), "min_free_gib": round(float(self.min_free) / sf.GIB, 3),
                "peak_swap_gib": round(self.peak_swap / sf.GIB, 3), "peak_process_tree_rss_gib": round(self.peak_rss / sf.GIB, 3)}


def run_stage(stage: str, df: pd.DataFrame, channels: np.ndarray, annotations: dict, spec: Spec, out_dir: Path, phase2_dir: Path, guard: sf.ResourceGuard,
              input_hashes: dict, n_jobs: int = MAX_WORKERS, rerun_reason: str | None = None, phase2_spec: sf.Spec | None = None) -> str:
    """Runs one stage. Returns gate_passed, loss_complete, complete or stopped; raises GateFailed if Phase 2 is not reproduced."""
    if stage not in STAGES:
        raise SystemExit(f"unknown stage {stage}")
    if n_jobs > MAX_WORKERS:
        raise SystemExit(f"at most {MAX_WORKERS} workers are allowed")
    check_out_dir(out_dir)
    check_frozen_rules()
    out_dir = Path(out_dir)
    ckpt = out_dir / "checkpoints"
    ckpt.mkdir(parents=True, exist_ok=True)
    sources = {p.name: sf.sha256_file(p) for p in (Path(__file__), Path(__file__).with_name("short_postprocess_rules.py"))}
    fp = fingerprint(spec, input_hashes, sources)
    manifest_path = out_dir / "run_manifest.json"
    previous = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    if previous.get("status") == "complete":
        raise SystemExit(f"{out_dir} already holds a complete run; a rerun needs a new --out-dir and --rerun-reason")

    def log(message: str) -> None:
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {message}\n"
        print(line, end="", flush=True)
        guard.check_write(len(line.encode()))
        with open(out_dir / "run.log", "ab") as handle:
            handle.write(line.encode())

    meter = ResourceMeter(guard)

    def manifest(status: str, **extra) -> None:
        head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=Path(__file__).parent).stdout.strip()
        sf.write_json(manifest_path, {"status": status, "stage_requested": stage, "label": LABEL, "spec": spec.as_dict(), "input_sha256": input_hashes,
                                      "source_sha256": sources, "rules_sha256": ruleset_sha256(), "fingerprint": fp, "git_head": head,
                                      "rerun_reason": rerun_reason, "n_jobs": n_jobs, "resources": meter.as_dict(), **extra}, guard)

    def stored(name: str):
        return sf.load_checkpoint(ckpt / name, fp)

    try:
        guard.check_start()
        with meter:
            manifest("running")
            with guard.watching():
                gate = stored("gate.json")
                if gate is None and stage != "gate":
                    raise SystemExit("run and review --stage gate first")
                if gate is None:
                    log("reproduction gate: repeating the exact Phase 2 selections, then the harness comparison")
                    check = reproduction_gate(df, channels, annotations, spec, phase2_dir, min(n_jobs, 2), phase2_spec).assign(stage=LABEL)
                    sf.atomic_write(out_dir / "reproduction_check.csv", check.to_csv(index=False).encode(), guard)
                    gate = {"passed": bool(check.passed.all()), "n_compared": len(check),
                            "n_by_kind": {str(k): int(v) for k, v in check.kind.value_counts().items()}}
                    sf.write_json(ckpt / "gate.json", {"fingerprint": fp, "result": gate}, guard)
                log(f"reproduction gate: {'passed' if gate['passed'] else 'FAILED'} ({gate['n_compared']} values)")
                if not gate["passed"]:
                    raise GateFailed("Phase 2 was not reproduced; see reproduction_check.csv")
                if stage == "gate":
                    manifest("gate_passed", gate=gate)
                    return "gate_passed"

                if stage == "experiment" and stored("loss.json") is None:
                    raise SystemExit("run and review --stage loss first")
                if stored("loss.json") is None:
                    log("loss classification at the committed Phase 2 operating points")
                    for table_name, table in loss_stage(df, annotations, spec, phase2_dir, guard).items():
                        sf.atomic_write(out_dir / table_name, table.to_csv(index=False).encode(), guard)
                    sf.write_json(ckpt / "loss.json", {"fingerprint": fp, "result": {"complete": True}}, guard)
                if stage == "loss":
                    manifest("loss_complete", gate=gate)
                    return "loss_complete"

                folds = sorted(int(f) for f in df.fold.unique())
                tasks = task_list(spec, folds)
                results, pending = {}, []
                for task in tasks:
                    previous_result = stored(f"{task.name}.json")
                    if previous_result is None:
                        pending.append(task)
                    else:
                        results[task.name] = previous_result
                log(f"{len(tasks) - len(pending)} of {len(tasks)} selection tasks already checkpointed")
                started, done = time.time(), 0
                for i in range(0, len(pending), n_jobs):
                    guard.check()
                    chunk = pending[i:i + n_jobs]
                    outputs = Parallel(n_jobs=n_jobs)(delayed(run_task)(t, df, channels, annotations, spec) for t in chunk)
                    for task, output in zip(chunk, outputs):
                        sf.write_json(ckpt / f"{task.name}.json", {"fingerprint": fp, "result": output}, guard)
                        results[task.name] = output
                        done += 1
                    log(f"{done} of {len(pending)} pending tasks done")
                    guard.check_projection(done, len(pending), time.time() - started)
                committed = sf.load_committed(phase2_dir, spec)
                tables = add_primary_verdict(final_tables(df, channels, annotations, results, committed, spec, guard), spec)
                guard.check_write(sf.FINAL_WRITE_ESTIMATE_BYTES)
                for table_name, table in tables.items():
                    sf.atomic_write(out_dir / table_name, table.to_csv(index=False).encode(), guard)
                sf.atomic_write(out_dir / "summary.md", summary_text(tables["comparison.csv"]).encode(), guard)
                manifest("complete", gate=gate)
                log(f"saved {out_dir}")
                return "complete"
    except sf.ResourceStop as e:
        with contextlib.suppress(sf.ResourceStop):
            log(f"STOPPED: {e}")
            manifest("stopped", stopped_by=str(e))
        return "stopped"
    except GateFailed:
        with contextlib.suppress(sf.ResourceStop):
            manifest("gate_failed")
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--confirm-real-data", action="store_true", help="required: acknowledges this stage was approved")
    parser.add_argument("--stage", choices=STAGES, default="gate")
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--n-jobs", type=int, default=MAX_WORKERS)
    parser.add_argument("--rerun-reason", default=None, help="required when a second output directory is used")
    args = parser.parse_args()
    if not args.confirm_real_data:
        raise SystemExit("refusing to touch real predictions without --confirm-real-data")
    if OUT_DIR.joinpath("run_manifest.json").exists() and args.out_dir.resolve() != OUT_DIR.resolve() and not args.rerun_reason:
        raise SystemExit("an earlier run exists; a second output directory needs --rerun-reason")
    from threadpoolctl import threadpool_limits
    os.nice(10)
    guard = sf.ResourceGuard(args.out_dir, max_seconds=MAX_SECONDS)
    df, hashes = sf.load_inputs()
    channels, channel_hash = load_channel_scores(df)
    annotations = load_all_annotations(df.subject_id.unique())
    with threadpool_limits(limits=1):
        status = run_stage(args.stage, df, channels, annotations, Spec(), args.out_dir, PHASE2_DIR, guard, {**hashes, "C1_channels": channel_hash},
                           args.n_jobs, args.rerun_reason)
    raise SystemExit(0 if status in ("gate_passed", "loss_complete", "complete") else 3)


if __name__ == "__main__":
    main()
