"""Event-level complementarity of saved held-out predictions, and alarm-level OR combinations with T-BD.

    .venv/bin/python -m modeling.complementarity check                 # reproduction gate only
    .venv/bin/python -m modeling.complementarity analyse               # gate, then the full analysis
    .venv/bin/python -m modeling.complementarity search --n-jobs 4     # LightGBM, LightGBM_ctx selections (step 5)

EXPLORATORY. Retrains nothing and changes no model, threshold or postprocessing setting. Every result here
looks at held-out labels, so a partner or rule chosen from these tables is not independently confirmed.

Inputs
  Saved held-out window predictions (all aligned row for row; checked) and the per-fold (postprocessing,
  threshold) selections each model already has:
    A0, ConvLSTM, RF             results/phase1/froc/selected.csv        (SVC = A0)
    A1, S, C0, C1                results/phase2/froc/selected.csv
    T-BD, T-B, T-D               results/temporal_c1/selected.csv
    LightGBM, LightGBM_ctx       results/complementarity/search/selected.csv, written by `search`, which runs
                                 modeling.phase1_froc.run_model unchanged (the same search that produced all
                                 the other selections). Models without selections are skipped.
  Each protocol uses its own selections ("own protocol"), FA/h targets 1 and 0.5.

Alarms
  For one model, the held-out alarms of fold f are modeling.events.match() on the fold's timeline with that fold's
  selected (smoothing, minimum duration, merge gap, threshold): exactly the detections behind every saved result.
  A detection is a merged group of runs; its span runs from its first to past its last flagged second.

Combining alarms (OR of final alarms, re-scored)
  The detections of several models are pooled. Detections whose spans overlap in time (same patient) become one
  combined alarm; its flagged seconds are the union of its members' flagged seconds. A combined alarm detects a
  reference event when one of its flagged seconds lies in the event, and is a false alarm when none of its flagged
  seconds lies in any event (majority) or in any expert-marked second (published, lenient rule), exactly the rules
  of modeling.events.match / modeling.protocols. Overlapping false alarms of two models therefore count once.
  Combining one model with itself reproduces that model exactly (checked).

Designs
  U1    T-BD at 1 FA/h  OR partner at 1 FA/h      unconstrained, combined FA/h above 1 is expected
  U0.5  T-BD at 0.5 FA/h OR partner at 0.5 FA/h   approximately budget-matched against T-BD alone at 1 FA/h
  The actual combined FA/h is always reported. The reference is standalone T-BD at 1 FA/h. Descriptive
  matched-FA comparators give T-BD alone, and the partner alone (requested partners only), at the combination's
  realised FA/h: the model's own 1 FA/h per-fold configurations with every fold's threshold moved the same number
  of steps along its quantile grid, interpolated in FA/h (stepped_curves_<protocol>.csv). The gain over the better
  single model at that FA/h is what complementarity adds. These comparators match on held-out FA/h, so they are
  descriptive only.

Bootstrap
  Paired patient bootstrap, 2,000 resamples, NumPy seed 0, all 79 patients, the resampling of
  modeling.dual_threshold.paired_bootstrap (whose sensitivity, short-sensitivity and FA/h intervals are reproduced;
  checked). Long seizures are >= 60 s.

Outputs in results/complementarity/ (refuses nothing; only this folder is written)
  reproduction_check.csv   every model's per-patient detections and protocol false alarms vs the saved tables
  event_detections.parquet one row per (model, protocol, FA/h target, reference event)
  singles.csv              per model: detected, unique, missed by T-BD but detected, false alarms
  pairs.csv                pairwise overlap of detected seizures and of false alarms (same protocol and target)
  tbd_partners.csv         ranked partners for T-BD, both designs, both protocols, all exclusions, with CIs
  breakdown.csv            designs and singles by patient, fold, duration bin and expert agreement
  summary.md               the tables above, labelled exploratory
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from modeling.common import RESULTS_DIR
from modeling.dual_threshold import N_BOOT, SEED, paired_bootstrap
from modeling.events import FA_TARGETS, QUANTILES, PostProcessing, load_all_annotations, match, postprocess_grid
from modeling.phase1_froc import load_assignments, protocol_timelines, run_model
from modeling.protocols import MAJORITY, PUBLISHED, Protocol

LABEL = ("EXPLORATORY: held-out labels inspected; patient-cross-fitted, not strictly nested; a partner chosen from "
         "these results is not independently confirmed")
OUT_DIR = RESULTS_DIR / "complementarity"
SEARCH_DIR = OUT_DIR / "search"
PROTOCOL_LIST = (MAJORITY, PUBLISHED)
METHOD = "postprocessed"
SHORT_S = 60
DURATION_EDGES = (0, 30, 60, 120, 180, np.inf)
DURATION_LABELS = ("<30 s", "30-60 s", "60-120 s", "120-180 s", "180+ s")
ANCHOR = "T-BD"
PARTNERS = ("A0", "C1", "T-B", "T-D", "LightGBM", "LightGBM_ctx")
SECONDARY = ("A1", "S", "C0", "ConvLSTM", "RF")
SEARCH_MODELS = ("LightGBM", "LightGBM_ctx")
EXCLUSIONS = {"all patients": (), "without 16": (16,), "without 41": (41,), "without 16 and 41": (16, 41)}
MATCH_STEPS = range(-40, 41)


@dataclass(frozen=True)
class Source:
    predictions: str          # relative to results/
    selection: str            # phase1 | phase2 | temporal | search
    name: str                 # model name in the selection file
    feature_set: str | None


MODELS = {
    "A0": Source("predictions_SVC_set2.parquet", "phase1", "SVC", "set2"),
    "ConvLSTM": Source("predictions_ConvLSTM_set2.parquet", "phase1", "ConvLSTM", "set2"),
    "RF": Source("predictions_RF_set2.parquet", "phase1", "RF", "set2"),
    "A1": Source("phase2/predictions/predictions_A1_phase2.parquet", "phase2", "A1", "phase2"),
    "S": Source("phase2/predictions/predictions_S_phase2.parquet", "phase2", "S", "phase2"),
    "C0": Source("phase2/predictions/predictions_C0_phase2.parquet", "phase2", "C0", "phase2"),
    "C1": Source("phase2/predictions/predictions_C1_phase2.parquet", "phase2", "C1", "phase2"),
    "T-BD": Source("temporal_c1/predictions/predictions_T-BD.parquet", "temporal", "T-BD", None),
    "T-B": Source("temporal_c1/predictions/predictions_T-B.parquet", "temporal", "T-B", None),
    "T-D": Source("temporal_c1/predictions/predictions_T-D.parquet", "temporal", "T-D", None),
    "LightGBM": Source("predictions_LightGBM_set2.parquet", "search", "LightGBM", "set2"),
    "LightGBM_ctx": Source("predictions_LightGBM_ctx_set2.parquet", "search", "LightGBM_ctx", "set2"),
}
SELECTION_DIRS = {"phase1": RESULTS_DIR / "phase1" / "froc", "phase2": RESULTS_DIR / "phase2" / "froc",
                  "search": SEARCH_DIR}
# Esther's esther-fa-reduction results/event_results_<model>.csv (majority, postprocessed): detected, false alarms.
ESTHER_MAJORITY = {("LightGBM", 1.0): (189, 110), ("LightGBM", 0.5): (133, 62),
                   ("LightGBM_ctx", 1.0): (172, 106), ("LightGBM_ctx", 0.5): (148, 55)}


# ---- inputs -----------------------------------------------------------------------------------------------

def load_predictions(model: str) -> pd.DataFrame:
    return pd.read_parquet(RESULTS_DIR / MODELS[model].predictions)


def check_alignment(preds: dict[str, pd.DataFrame]) -> None:
    ref = next(iter(preds.values()))
    for name, p in preds.items():
        for col in ("subject_id", "start_s", "end_s", "label", "eligible", "fold"):
            if not np.array_equal(p[col].to_numpy(), ref[col].to_numpy()):
                raise SystemExit(f"{name}: column {col} does not match the other prediction files")
        if p.score[p.eligible.astype(bool)].isna().any():
            raise SystemExit(f"{name}: missing scores on eligible windows")


def has_selection(model: str) -> bool:
    src = MODELS[model]
    if src.selection == "temporal":
        return True
    path = SELECTION_DIRS[src.selection] / "selected.csv"
    return path.exists() and (pd.read_csv(path).model == src.name).any()


def assignment(model: str, protocol: Protocol, target: float) -> dict[int, tuple[PostProcessing, float]]:
    """{fold: (configuration, threshold)} of the model's saved own-protocol postprocessed selection."""
    src = MODELS[model]
    if src.selection != "temporal":
        return load_assignments(SELECTION_DIRS[src.selection], src.name, src.feature_set, protocol.name, target)[METHOD]
    sel = pd.read_csv(RESULTS_DIR / "temporal_c1" / "selected.csv")
    sel = sel[(sel.run == src.name) & (sel.method == METHOD) & (sel.protocol == protocol.name)
              & np.isclose(sel.fa_target, target)]
    if len(sel) != 5:
        raise SystemExit(f"{model}: expected 5 folds in temporal_c1/selected.csv, found {len(sel)}")
    return {int(r.fold): (PostProcessing(int(r.smooth), int(r.min_duration_s), int(r.merge_gap_s)), float(r.threshold))
            for r in sel.itertuples()}


# ---- alarms -------------------------------------------------------------------------------------------------

@dataclass
class Alarms:
    """Held-out detections of one model (or a combination) on the global protocol timeline."""
    det_start: np.ndarray       # global timeline index of the first flagged second
    det_end: np.ndarray         # global index past the last flagged second
    det_events: np.ndarray      # reference events overlapped by flagged seconds
    det_ambiguous: np.ndarray   # flagged seconds touch expert-marked, non-reference time
    on: np.ndarray              # flagged seconds
    event_detected: np.ndarray  # per event row
    event_alarm_s: np.ndarray   # earliest alarm time of a detecting detection, inf if none

    def false_alarm(self, protocol: Protocol) -> np.ndarray:
        fa = self.det_events == 0
        return fa & ~self.det_ambiguous if protocol.fa_lenient else fa


@dataclass
class Reference:
    """Protocol timeline layout shared by every model (checked), and its events."""
    protocol: Protocol
    subject_id: np.ndarray
    fold: np.ndarray
    second: np.ndarray
    evaluable: np.ndarray
    event: np.ndarray
    ambiguous: np.ndarray
    events: pd.DataFrame


def model_alarms(pred: pd.DataFrame, annotations: dict, protocol: Protocol, assign: dict,
                 ref: Reference | None = None, built: tuple | None = None) -> tuple[Alarms, Reference]:
    timelines, events = built or protocol_timelines(pred, annotations, protocol, {cfg.smooth for cfg, _ in assign.values()})
    tl0 = next(iter(timelines.values()))
    if ref is None:
        ref = Reference(protocol, tl0.subject_id, tl0.fold, tl0.second, tl0.evaluable, tl0.event, tl0.ambiguous, events)
    for tl in timelines.values():
        if not (np.array_equal(tl.subject_id, ref.subject_id) and np.array_equal(tl.event, ref.event)
                and np.array_equal(tl.evaluable, ref.evaluable) and np.array_equal(tl.ambiguous, ref.ambiguous)):
            raise SystemExit("timeline layouts differ between models or smoothings")
    if not events.equals(ref.events):
        raise SystemExit("reference events differ between models")
    n = len(ref.subject_id)
    on = np.zeros(n, bool)
    starts, ends, n_ev, amb = [], [], [], []
    event_alarm = np.full(len(events), np.inf)
    for fold, (cfg, threshold) in sorted(assign.items()):
        tl = timelines[cfg.smooth]
        pos = np.flatnonzero(tl.fold == fold)
        m = match(tl.subset(tl.fold == fold), threshold, len(events), cfg.min_duration_s, cfg.merge_gap_s)
        on[pos[m["on"]]] = True
        starts.append(pos[m["det_start"]])
        ends.append(pos[m["det_end"] - 1] + 1)
        n_ev.append(m["det_n_events"])
        amb.append(m["det_ambiguous"])
        event_alarm = np.minimum(event_alarm, m["event_alarm_s"])
    order = np.argsort(np.concatenate(starts), kind="stable")
    alarms = Alarms(np.concatenate(starts)[order], np.concatenate(ends)[order], np.concatenate(n_ev)[order],
                    np.concatenate(amb)[order], on, np.isfinite(event_alarm), event_alarm)
    return alarms, ref


def combine(parts: list[Alarms], ref: Reference) -> Alarms:
    """OR of final alarms: overlapping detection spans merge into one combined alarm (module doc)."""
    start = np.concatenate([a.det_start for a in parts])
    end = np.concatenate([a.det_end for a in parts])
    order = np.argsort(start, kind="stable")
    s, e = start[order], end[order]
    running_end = np.maximum.accumulate(e)
    new = np.r_[True, s[1:] >= running_end[:-1]]
    comp_sorted = np.cumsum(new) - 1
    comp = np.empty(len(start), np.int64)
    comp[order] = comp_sorted
    n_comp = int(comp_sorted[-1]) + 1 if len(s) else 0
    first = np.flatnonzero(new)
    c_start = s[first]
    c_end = np.maximum.reduceat(e, first) if len(first) else np.array([], np.int64)

    on = np.zeros_like(parts[0].on)
    comp_of_second = np.full(len(on), -1, np.int64)
    offset = 0
    for a in parts:
        idx = np.flatnonzero(a.on)
        parent = np.searchsorted(a.det_start, idx, side="right") - 1
        comp_of_second[idx] = comp[offset + parent]
        on |= a.on
        offset += len(a.det_start)
    idx = np.flatnonzero(on)
    hit = idx[ref.event[idx] >= 0]
    pairs = np.unique(comp_of_second[hit] * max(len(ref.events), 1) + ref.event[hit])
    det_events = np.bincount(pairs // max(len(ref.events), 1), minlength=n_comp)
    amb_idx = idx[ref.ambiguous[idx]]
    det_amb = np.bincount(comp_of_second[amb_idx], minlength=n_comp) > 0
    event_alarm = np.minimum.reduce([a.event_alarm_s for a in parts])
    return Alarms(c_start, c_end, det_events, det_amb, on, np.isfinite(event_alarm), event_alarm)


# ---- per-patient and per-event tables -----------------------------------------------------------------------

def hours_by_subject(ref: Reference) -> pd.Series:
    keep = ref.evaluable & ~ref.ambiguous if ref.protocol.hours_agreed else ref.evaluable
    subjects = np.unique(ref.subject_id)
    return pd.Series(np.bincount(np.searchsorted(subjects, ref.subject_id[keep]), minlength=len(subjects)) / 3600,
                     index=subjects)


def event_frame(a: Alarms, ref: Reference) -> pd.DataFrame:
    """One row per evaluable reference event: detected, latency, alarm coverage, alarm active at the end."""
    ev = ref.events
    ok = ev.evaluable_s.to_numpy() > 0
    rows = np.flatnonzero(ok)
    in_event = ref.event >= 0
    covered = np.bincount(ref.event[in_event & a.on & ref.evaluable], minlength=len(ev))
    # global index of each event's last second: events are contiguous on the timeline
    last = np.full(len(ev), -1)
    idx = np.flatnonzero(in_event)
    np.maximum.at(last, ref.event[idx], idx)
    out = ev.loc[rows, ["subject_id", "fold", "event_id", "start_s", "end_s", "duration_s", "evaluable_s"]].copy()
    out.insert(0, "event_row", rows)
    out["detected"] = a.event_detected[rows]
    out["latency_s"] = np.where(out.detected, np.maximum(0, a.event_alarm_s[rows] - out.start_s), np.nan)
    out["coverage"] = covered[rows] / out.evaluable_s
    out["on_at_end"] = a.on[last[rows]]
    return out.reset_index(drop=True)


def patient_frame(a: Alarms, ref: Reference, ev: pd.DataFrame) -> pd.DataFrame:
    """Per patient (all 79): events, detections (all, short, long), protocol false alarms and hours."""
    hours = hours_by_subject(ref)
    subjects = hours.index.to_numpy()
    fa_subject = ref.subject_id[a.det_start[a.false_alarm(ref.protocol)]]
    short = ev.duration_s < SHORT_S
    g = ev.assign(short=short, long=~short, det_short=ev.detected & short, det_long=ev.detected & ~short).groupby("subject_id")
    t = pd.DataFrame({"n_events": g.size(), "n_detected": g.detected.sum(), "n_events_short": g.short.sum(),
                      "n_detected_short": g.det_short.sum(), "n_events_long": g.long.sum(),
                      "n_detected_long": g.det_long.sum()}).reindex(subjects, fill_value=0)
    t["n_false_alarms_protocol"] = pd.Series(fa_subject).value_counts().reindex(subjects, fill_value=0).to_numpy()
    t["hours_protocol"] = hours.to_numpy()
    folds = pd.Series(ref.fold, index=ref.subject_id).groupby(level=0).first()
    t.insert(0, "fold", folds.reindex(subjects).to_numpy())
    return t.rename_axis("subject_id").reset_index()


def pooled(pat: pd.DataFrame, exclude=()) -> dict:
    p = pat[~pat.subject_id.isin(exclude)]
    s = p.sum(numeric_only=True)
    div = lambda a, b: a / b if b else np.nan
    return {"n_events": int(s.n_events), "n_detected": int(s.n_detected),
            "sensitivity": div(s.n_detected, s.n_events),
            "n_events_short": int(s.n_events_short), "sensitivity_short": div(s.n_detected_short, s.n_events_short),
            "n_events_long": int(s.n_events_long), "sensitivity_long": div(s.n_detected_long, s.n_events_long),
            "n_false_alarms": int(s.n_false_alarms_protocol), "hours": float(s.hours_protocol),
            "fa_per_h": div(s.n_false_alarms_protocol, s.hours_protocol)}


def bootstrap(ref_pat: pd.DataFrame, arm_pat: pd.DataFrame, exclude=(), n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    """95% paired patient-bootstrap intervals of arm - reference (resampling of dual_threshold.paired_bootstrap)."""
    r = ref_pat[~ref_pat.subject_id.isin(exclude)].sort_values("subject_id").reset_index(drop=True)
    d = arm_pat.set_index("subject_id").loc[r.subject_id].reset_index()
    idx = np.random.default_rng(seed).integers(0, len(r), size=(n_boot, len(r)))

    def ratio(t, num, den):
        return t[num].to_numpy(float)[idx].sum(1) / t[den].to_numpy(float)[idx].sum(1)

    out = {}
    with np.errstate(invalid="ignore", divide="ignore"):
        for key, num, den in [("d_sensitivity", "n_detected", "n_events"),
                              ("d_sensitivity_short", "n_detected_short", "n_events_short"),
                              ("d_sensitivity_long", "n_detected_long", "n_events_long"),
                              ("d_fa_per_h", "n_false_alarms_protocol", "hours_protocol")]:
            v = ratio(d, num, den) - ratio(r, num, den)
            lo, hi = np.nanpercentile(v, [2.5, 97.5])
            out[f"{key}_ci_low"], out[f"{key}_ci_high"] = float(lo), float(hi)
    return out


# ---- matched-FA comparator ----------------------------------------------------------------------------------

def stepped_curve(pred: pd.DataFrame, annotations: dict, protocol: Protocol, assign: dict, ref: Reference) -> pd.DataFrame:
    """Pooled held-out (FA/h, sensitivity) of one model with every fold's threshold moved `step` grid steps."""
    built = protocol_timelines(pred, annotations, protocol, {cfg.smooth for cfg, _ in assign.values()})
    timelines = built[0]
    grids = {k: np.unique(np.quantile(tl.score[tl.evaluable], QUANTILES)) for k, tl in timelines.items()}
    rows = []
    for step in MATCH_STEPS:
        stepped = {}
        for fold, (cfg, t) in assign.items():
            g = grids[cfg.smooth]
            i = int(np.clip(np.argmin(np.abs(g - t)) + step, 0, len(g) - 1))
            stepped[fold] = (cfg, float(t) if step == 0 else float(g[i]))
        a, _ = model_alarms(pred, annotations, protocol, stepped, ref, built)
        p = pooled(patient_frame(a, ref, event_frame(a, ref)))
        rows.append({"step": step, **p})
    return pd.DataFrame(rows)


def at_fa(curve: pd.DataFrame, fa: float, column: str) -> float:
    c = curve.sort_values("fa_per_h").drop_duplicates("fa_per_h")
    if fa < c.fa_per_h.min() or fa > c.fa_per_h.max():
        return np.nan
    return float(np.interp(fa, c.fa_per_h, c[column]))


# ---- reproduction gate --------------------------------------------------------------------------------------

def saved_patient_counts(model: str, protocol: str, target: float) -> pd.DataFrame | None:
    """Saved per-patient (n_detected, n_false_alarms_protocol), or None where only pooled counts were saved."""
    src = MODELS[model]
    if src.selection == "temporal":
        t = pd.read_csv(RESULTS_DIR / "temporal_c1" / "per_patient.csv")
        t = t[(t.method == model) & (t.protocol == protocol) & np.isclose(t.fa_target, target)]
    elif src.selection == "phase2" or model == "A0":
        t = pd.read_csv(RESULTS_DIR / "phase2" / "per_patient.csv")
        t = t[(t.arm == model) & (t.protocol == protocol) & np.isclose(t.fa_target, target)]
    else:
        return None
    return t.set_index("subject_id")[["n_detected", "n_false_alarms_protocol"]] if len(t) else None


def saved_pooled_counts(model: str, protocol: str, target: float) -> tuple[int, int] | None:
    src = MODELS[model]
    if src.selection in ("phase1", "phase2", "search"):
        path = SELECTION_DIRS[src.selection] / "operating_points.csv"
        if path.exists():
            p = pd.read_csv(path)
            p = p[(p.model == src.name) & (p.protocol == protocol) & (p.choice == "own protocol")
                  & (p.method == METHOD) & np.isclose(p.fa_target, target)]
            if len(p) == 1:
                return int(p.n_detected.iloc[0]), int(p.n_false_alarms_protocol.iloc[0])
    return None


def reproduction_rows(model: str, protocol: Protocol, target: float, a: Alarms, ref: Reference, pat: pd.DataFrame) -> list[dict]:
    rows = []
    mine = pat.set_index("subject_id")
    saved = saved_patient_counts(model, protocol.name, target)
    if saved is not None:
        joined = saved.merge(mine[["n_detected", "n_false_alarms_protocol"]], left_index=True, right_index=True,
                             how="outer", suffixes=("", "_here")).fillna(0)
        bad = ((joined.n_detected != joined.n_detected_here)
               | (joined.n_false_alarms_protocol != joined.n_false_alarms_protocol_here)).sum()
        rows.append({"model": model, "protocol": protocol.name, "fa_target": target, "check": "per patient",
                     "saved": f"{int(saved.n_detected.sum())} det, {int(saved.n_false_alarms_protocol.sum())} FA",
                     "here": f"{int(mine.n_detected.sum())} det, {int(mine.n_false_alarms_protocol.sum())} FA",
                     "passed": bool(bad == 0)})
    pooled_saved = saved_pooled_counts(model, protocol.name, target)
    if pooled_saved is not None:
        here = (int(mine.n_detected.sum()), int(mine.n_false_alarms_protocol.sum()))
        rows.append({"model": model, "protocol": protocol.name, "fa_target": target, "check": "pooled",
                     "saved": f"{pooled_saved[0]} det, {pooled_saved[1]} FA", "here": f"{here[0]} det, {here[1]} FA",
                     "passed": here == pooled_saved})
    if protocol.name == "majority" and (model, target) in ESTHER_MAJORITY:
        exp = ESTHER_MAJORITY[(model, target)]
        here = (int(mine.n_detected.sum()), int(mine.n_false_alarms_protocol.sum()))
        rows.append({"model": model, "protocol": protocol.name, "fa_target": target,
                     "check": "esther-fa-reduction event_results", "saved": f"{exp[0]} det, {exp[1]} FA",
                     "here": f"{here[0]} det, {here[1]} FA", "passed": here == exp})
    # combining a model with itself must change nothing
    self_pat = patient_frame(combine([a, a], ref), ref, event_frame(combine([a, a], ref), ref))
    rows.append({"model": model, "protocol": protocol.name, "fa_target": target, "check": "combine(self, self)",
                 "saved": "", "here": "", "passed": bool(self_pat.equals(pat))})
    return rows


# ---- analysis -----------------------------------------------------------------------------------------------

def agreement(ev: pd.DataFrame, annotations: dict) -> pd.Series:
    """Expert agreement of each event: share of its seconds marked by all three experts."""
    def frac(r):
        a = annotations[int(r.subject_id)][:, int(r.start_s):int(r.end_s)]
        return float(((np.nan_to_num(a) == 1).sum(0) == 3).mean())
    f = ev.apply(frac, axis=1)
    return pd.cut(f, [-0.01, 0.0, 0.5, 1.0], labels=["2 of 3 only", "partly all 3 (<=50%)", "mostly all 3 (>50%)"])


def overlap_spans(a_start, a_end, b_start, b_end) -> np.ndarray:
    """Per span of a: overlaps some span of b (both sorted by start, non-overlapping within each)."""
    j = np.searchsorted(b_start, a_end, side="left") - 1          # last b starting before a ends
    ok = j >= 0
    out = np.zeros(len(a_start), bool)
    out[ok] = b_end[j[ok]] > a_start[ok]
    return out


def design_row(name: str, partner: str, protocol: Protocol, combo_pat, combo_ev, ref_pat, ref_ev, tbd_strict_ev,
               part_ev, n_fa_parts: tuple[int, int], n_fa_combo: int, exclude, label: str, matched: float) -> dict:
    keep = ~combo_ev.subject_id.isin(exclude)
    c, r = combo_ev[keep], ref_ev[keep]
    recovered = int((c.detected.to_numpy() & ~r.detected.to_numpy()).sum())
    lost = int((r.detected.to_numpy() & ~c.detected.to_numpy()).sum())
    strict_lost = r.detected.to_numpy() & ~tbd_strict_ev[keep].detected.to_numpy()
    rec_by_partner = strict_lost & part_ev[keep].detected.to_numpy()
    gain_by_patient = pd.Series(c.detected.to_numpy().astype(int) - r.detected.to_numpy().astype(int),
                                index=c.subject_id.to_numpy()).groupby(level=0).sum()
    net = int(gain_by_patient.sum())
    top = gain_by_patient.idxmax() if net > 0 else None
    p, q = pooled(combo_pat, exclude), pooled(ref_pat, exclude)
    return {"design": name, "partner": partner, "protocol": protocol.name, "exclusion": label,
            "sensitivity": p["sensitivity"], "sensitivity_short": p["sensitivity_short"],
            "sensitivity_long": p["sensitivity_long"], "fa_per_h": p["fa_per_h"], "n_detected": p["n_detected"],
            "n_events": p["n_events"],
            "tbd1_sensitivity": q["sensitivity"], "tbd1_sensitivity_short": q["sensitivity_short"],
            "tbd1_sensitivity_long": q["sensitivity_long"], "tbd1_fa_per_h": q["fa_per_h"],
            "d_sensitivity": p["sensitivity"] - q["sensitivity"],
            "d_sensitivity_short": p["sensitivity_short"] - q["sensitivity_short"],
            "d_sensitivity_long": p["sensitivity_long"] - q["sensitivity_long"],
            "d_fa_per_h": p["fa_per_h"] - q["fa_per_h"],
            **bootstrap(ref_pat, combo_pat, exclude),
            "recovered_vs_tbd1": recovered, "lost_vs_tbd1": lost, "net_vs_tbd1": recovered - lost,
            "tbd_lost_by_stricter_threshold": int(strict_lost.sum()),
            "of_which_partner_recovers": int(rec_by_partner.sum()),
            "n_patients_net_positive": int((gain_by_patient > 0).sum()),
            "n_patients_net_negative": int((gain_by_patient < 0).sum()),
            "top_patient": top, "top_patient_share_of_net": float(gain_by_patient.max() / net) if net > 0 else np.nan,
            "fa_tbd_part": n_fa_parts[0], "fa_partner_part": n_fa_parts[1], "fa_combined": n_fa_combo,
            "fa_consolidated": n_fa_parts[0] + n_fa_parts[1] - n_fa_combo,
            "tbd_alone_sensitivity_at_combined_fa": matched, "label": LABEL}


def breakdown_rows(key: dict, ev: pd.DataFrame, pat: pd.DataFrame) -> list[dict]:
    rows = []
    for dim in ("duration_bin", "agreement"):
        g = ev.groupby(dim, observed=True).detected.agg(["size", "sum"])
        rows += [{**key, "dimension": dim, "level": str(level), "n_events": int(r["size"]), "n_detected": int(r["sum"])}
                 for level, r in g.iterrows()]
    for dim in ("fold", "subject_id"):            # every patient, including those without seizures (false alarms)
        g = pat.groupby(dim)[["n_events", "n_detected", "n_events_short", "n_detected_short",
                              "n_false_alarms_protocol", "hours_protocol"]].sum()
        rows += [{**key, "dimension": dim, "level": str(level), "n_events": int(r.n_events),
                  "n_detected": int(r.n_detected), "n_events_short": int(r.n_events_short),
                  "n_detected_short": int(r.n_detected_short), "n_false_alarms": int(r.n_false_alarms_protocol),
                  "hours": float(r.hours_protocol)} for level, r in g.iterrows()]
    return rows


def md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    fmt = lambda v: (f"{v:.3f}" if isinstance(v, float) and not np.isnan(v) else ("" if isinstance(v, float) else str(v)))
    return "\n".join(["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
                     + ["| " + " | ".join(fmt(v) for v in r) + " |" for r in df.itertuples(index=False)])


def run_analysis(out_dir: Path, gate_only: bool) -> None:
    models = [m for m in MODELS if has_selection(m)]
    skipped = [m for m in MODELS if m not in models]
    if skipped:
        print(f"no selections yet, skipped: {', '.join(skipped)}")
    preds = {m: load_predictions(m) for m in models}
    check_alignment(preds)
    annotations = load_all_annotations(preds[ANCHOR].subject_id.unique())
    out_dir.mkdir(parents=True, exist_ok=True)

    alarms, events, patients, refs, repro = {}, {}, {}, {}, []
    for protocol in PROTOCOL_LIST:
        ref = None
        for target in FA_TARGETS:
            for m in models:
                a, ref = model_alarms(preds[m], annotations, protocol, assignment(m, protocol, target), ref)
                ev = event_frame(a, ref)
                pat = patient_frame(a, ref, ev)
                alarms[m, protocol.name, target], events[m, protocol.name, target] = a, ev
                patients[m, protocol.name, target] = pat
                repro += reproduction_rows(m, protocol, target, a, ref, pat)
        refs[protocol.name] = ref
    # the bootstrap here must reproduce dual_threshold.paired_bootstrap on a saved comparison
    key_c1 = ("C1", "majority", 1.0)
    pb = paired_bootstrap(patients[key_c1], patients[ANCHOR, "majority", 1.0], events[key_c1], events[ANCHOR, "majority", 1.0])
    mine = bootstrap(patients[key_c1], patients[ANCHOR, "majority", 1.0])
    same = all(np.isclose(pb[k], mine[k]) for k in ("d_sensitivity_ci_low", "d_sensitivity_ci_high",
                                                     "d_sensitivity_short_ci_low", "d_fa_per_h_ci_high"))
    repro.append({"model": "T-BD vs C1", "protocol": "majority", "fa_target": 1.0,
                  "check": "bootstrap = dual_threshold.paired_bootstrap", "saved": "", "here": "", "passed": same})
    repro = pd.DataFrame(repro)
    repro.to_csv(out_dir / "reproduction_check.csv", index=False)
    print(repro.to_string(index=False))
    if not repro.passed.all():
        raise SystemExit("reproduction gate failed; nothing else written")
    print("reproduction gate passed")
    if gate_only:
        return

    # per-event table with duration bins and expert agreement
    agree = {p: agreement(refs[p].events, annotations) for p in refs}
    for k, ev in events.items():
        ev["duration_bin"] = pd.cut(ev.duration_s, DURATION_EDGES, right=False, labels=DURATION_LABELS)
        ev["agreement"] = agree[k[1]].loc[ev.event_row].to_numpy()
    pd.concat([ev.assign(model=k[0], protocol=k[1], fa_target=k[2]) for k, ev in events.items()]).to_parquet(
        out_dir / "event_detections.parquet", index=False)

    # singles and pairwise overlap
    singles, pairs, breakdown = [], [], []
    for protocol in PROTOCOL_LIST:
        ref = refs[protocol.name]
        for target in FA_TARGETS:
            det = pd.DataFrame({m: events[m, protocol.name, target].detected for m in models})
            tbd = det[ANCHOR]
            for m in models:
                a = alarms[m, protocol.name, target]
                others = det.drop(columns=m).any(axis=1)
                singles.append({"model": m, "protocol": protocol.name, "fa_target": target,
                                **pooled(patients[m, protocol.name, target]),
                                "unique_vs_all_models": int((det[m] & ~others).sum()),
                                "unique_vs_partner_set": int((det[m] & ~det[[x for x in (ANCHOR, *PARTNERS)
                                                                             if x in det and x != m]].any(axis=1)).sum()),
                                "detected_missed_by_tbd": int((det[m] & ~tbd).sum()),
                                "tbd_detected_missed_by_model": int((tbd & ~det[m]).sum()),
                                "label": LABEL})
                breakdown += breakdown_rows({"kind": "single", "name": m, "protocol": protocol.name, "fa_target": target},
                                            events[m, protocol.name, target], patients[m, protocol.name, target])
            for i, x in enumerate(models):
                for y in models[i + 1:]:
                    ax, ay = alarms[x, protocol.name, target], alarms[y, protocol.name, target]
                    fx, fy = ax.false_alarm(protocol), ay.false_alarm(protocol)
                    both = combine([ax, ay], ref)
                    n_fa_union = int(both.false_alarm(protocol).sum())
                    fx_overlap = overlap_spans(ax.det_start[fx], ax.det_end[fx], ay.det_start[fy], ay.det_end[fy]).sum()
                    fy_overlap = overlap_spans(ay.det_start[fy], ay.det_end[fy], ax.det_start[fx], ax.det_end[fx]).sum()
                    dx, dy = det[x].to_numpy(), det[y].to_numpy()
                    pairs.append({"model_a": x, "model_b": y, "protocol": protocol.name, "fa_target": target,
                                  "det_a": int(dx.sum()), "det_b": int(dy.sum()), "det_both": int((dx & dy).sum()),
                                  "det_only_a": int((dx & ~dy).sum()), "det_only_b": int((~dx & dy).sum()),
                                  "det_union": int((dx | dy).sum()),
                                  "det_jaccard": float((dx & dy).sum() / max((dx | dy).sum(), 1)),
                                  "fa_a": int(fx.sum()), "fa_b": int(fy.sum()), "fa_combined": n_fa_union,
                                  "fa_consolidated": int(fx.sum() + fy.sum() - n_fa_union),
                                  "fa_a_overlapping_b_fa": int(fx_overlap), "fa_b_overlapping_a_fa": int(fy_overlap),
                                  "fa_overlap_share": float((fx.sum() + fy.sum() - n_fa_union) / max(min(fx.sum(), fy.sum()), 1)),
                                  "combined_fa_per_h": n_fa_union / pooled(patients[x, protocol.name, target])["hours"],
                                  "label": LABEL})
    singles, pairs = pd.DataFrame(singles), pd.DataFrame(pairs)
    singles.to_csv(out_dir / "singles.csv", index=False)
    pairs.to_csv(out_dir / "pairs.csv", index=False)

    # T-BD partner designs
    rows = []
    partners = [p for p in (*PARTNERS, *SECONDARY) if p in models]
    for protocol in PROTOCOL_LIST:
        ref = refs[protocol.name]
        tbd1 = alarms[ANCHOR, protocol.name, 1.0]
        ref_pat, ref_ev = patients[ANCHOR, protocol.name, 1.0], events[ANCHOR, protocol.name, 1.0]
        curves = {m: stepped_curve(preds[m], annotations, protocol, assignment(m, protocol, 1.0), ref)
                  for m in (ANCHOR, *PARTNERS) if m in models}
        pd.concat([c.assign(model=m) for m, c in curves.items()]).to_csv(
            out_dir / f"stepped_curves_{protocol.name}.csv", index=False)
        curve = curves[ANCHOR]
        for partner in partners:
            for design, target in (("U1", 1.0), ("U0.5", 0.5)):
                at, ap = alarms[ANCHOR, protocol.name, target], alarms[partner, protocol.name, target]
                combo = combine([at, ap], ref)
                cev = event_frame(combo, ref)
                cev["duration_bin"] = pd.cut(cev.duration_s, DURATION_EDGES, right=False, labels=DURATION_LABELS)
                cev["agreement"] = agree[protocol.name].loc[cev.event_row].to_numpy()
                cpat = patient_frame(combo, ref, cev)
                fa_parts = (int(at.false_alarm(protocol).sum()), int(ap.false_alarm(protocol).sum()))
                combo_fa = pooled(cpat)["fa_per_h"]
                matched = at_fa(curve, combo_fa, "sensitivity")
                partner_alone = at_fa(curves[partner], combo_fa, "sensitivity") if partner in curves else np.nan
                for label, excl in EXCLUSIONS.items():
                    row = design_row(design, partner, protocol, cpat, cev, ref_pat, ref_ev,
                                     events[ANCHOR, protocol.name, target], events[partner, protocol.name, target],
                                     fa_parts, int(combo.false_alarm(protocol).sum()), excl, label,
                                     matched if not excl else np.nan)
                    row["partner_alone_sensitivity_at_combined_fa"] = partner_alone if not excl else np.nan
                    row["best_single_at_combined_fa"] = np.nanmax([matched, partner_alone]) if not excl else np.nan
                    row["gain_over_best_single_at_combined_fa"] = (row["sensitivity"] - row["best_single_at_combined_fa"]
                                                                   if not excl else np.nan)
                    rows.append(row)
                breakdown += breakdown_rows({"kind": design, "name": f"T-BD + {partner}", "protocol": protocol.name,
                                             "fa_target": target}, cev, cpat)
                del combo
    tbd = pd.DataFrame(rows)
    tbd["tier"] = np.where(tbd.partner.isin(PARTNERS), "requested", "secondary")
    tbd.to_csv(out_dir / "tbd_partners.csv", index=False)
    pd.DataFrame(breakdown).to_csv(out_dir / "breakdown.csv", index=False)
    write_summary(out_dir, repro, singles, pairs, tbd, skipped)
    print(f"wrote {out_dir}")


def write_summary(out_dir: Path, repro, singles, pairs, tbd, skipped) -> None:
    pct = lambda v: f"{100 * v:.1f}%"
    lines = ["# Event-level complementarity with T-BD", "", f"**{LABEL}.** Nothing here was trained or tuned.", "",
             f"Reproduction gate: {int(repro.passed.sum())} of {len(repro)} checks passed."]
    if skipped:
        lines.append(f"Models without saved selections (skipped): {', '.join(skipped)}.")
    for protocol in ("majority", "published"):
        lines += ["", f"## {protocol}", "", "### Single models", ""]
        s = singles[singles.protocol == protocol][["model", "fa_target", "n_detected", "n_events", "sensitivity",
                                                   "sensitivity_short", "sensitivity_long", "fa_per_h",
                                                   "unique_vs_all_models", "detected_missed_by_tbd"]]
        lines.append(md_table(s))
        for design in ("U0.5", "U1"):
            t = tbd[(tbd.protocol == protocol) & (tbd.design == design) & (tbd.exclusion == "all patients")]
            t = t.sort_values("d_sensitivity", ascending=False)
            lines += ["", f"### T-BD partners, {design} (reference: T-BD alone at 1 FA/h)", "",
                      md_table(t[["partner", "tier", "sensitivity", "d_sensitivity", "d_sensitivity_ci_low",
                                  "d_sensitivity_ci_high", "sensitivity_short", "d_sensitivity_short_ci_low",
                                  "sensitivity_long", "fa_per_h", "recovered_vs_tbd1", "lost_vs_tbd1",
                                  "fa_consolidated", "top_patient", "top_patient_share_of_net",
                                  "tbd_alone_sensitivity_at_combined_fa", "partner_alone_sensitivity_at_combined_fa",
                                  "gain_over_best_single_at_combined_fa"]])]
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n")


# ---- step 5: selections for Esther's models -----------------------------------------------------------------

def _search(model: str, protocol: Protocol) -> tuple[str, str, dict]:
    pred = load_predictions(model)
    annotations = load_all_annotations(pred.subject_id.unique())
    return model, protocol.name, run_model(pred, annotations, [protocol], postprocess_grid(), FA_TARGETS)


def run_search(n_jobs: int) -> None:
    """modeling.phase1_froc.run_model, unchanged, for LightGBM and LightGBM_ctx under majority and published."""
    SEARCH_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    tasks = [(m, p) for m in SEARCH_MODELS for p in PROTOCOL_LIST]
    done = Parallel(n_jobs=n_jobs)(delayed(_search)(m, p) for m, p in tasks)
    selected, points = [], []
    for model, protocol, out in done:
        selected += [{"model": model, "feature_set": "set2", **r} for r in out["selected"]]
        points += [{"model": model, "feature_set": "set2", **r} for r in out["points"]]
    pd.DataFrame(selected).to_csv(SEARCH_DIR / "selected.csv", index=False)
    pd.DataFrame(points).to_csv(SEARCH_DIR / "operating_points.csv", index=False)
    (SEARCH_DIR / "run_manifest.json").write_text(json.dumps(
        {"models": SEARCH_MODELS, "protocols": [p.name for p in PROTOCOL_LIST], "fa_targets": FA_TARGETS,
         "configs": len(postprocess_grid()), "procedure": "modeling.phase1_froc.run_model (unchanged)",
         "minutes": round((time.time() - t0) / 60, 1)}, indent=2))
    print(f"search done in {(time.time() - t0) / 60:.1f} min; wrote {SEARCH_DIR}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("command", choices=["check", "analyse", "search"])
    parser.add_argument("--n-jobs", type=int, default=4)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args()
    if args.command == "search":
        run_search(args.n_jobs)
    else:
        run_analysis(args.out_dir, gate_only=args.command == "check")


if __name__ == "__main__":
    sys.exit(main())
