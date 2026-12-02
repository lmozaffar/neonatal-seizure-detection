"""Event-level evaluation of the saved held-out predictions against the experts' per-second consensus.

    .venv/bin/python -m modeling.events                                   # baseline: ConvLSTM, SVC, RF on set 2
    .venv/bin/python -m modeling.events --models RF --sets set1 set2 --out-dir results/test
    .venv/bin/python -m modeling.events --postprocess                     # smoothing / merging / min duration grid

Reads results/predictions_<model>_<set>.parquet (from run_experiments.py and
run_convlstm.py) and the three annotation CSVs (helsinki.labeling.load_annotations).
Needs no EEG and retrains nothing.

Reference events
  A second is consensus seizure when at least CONSENSUS_MIN_VOTES (2) of the 3
  experts mark it, and annotated only if all three experts have a value for it,
  exactly as in helsinki.labeling.label_windows. A reference event is a run of
  consecutive consensus seconds. Events are not merged: a 1 s break makes two
  events. Window labels are not used, so events shorter than 6 s are kept.

Score timeline (one value per second)
  Second t takes the score of the earliest-ending eligible window that contains
  it, and its decision time is that window's end_s. With 12 s windows every 6 s,
  each window therefore scores its newest 6 s (all 12 s for a recording's first
  window, and 12 s when the window before it is ineligible). Scores are never
  averaged here, so their scale does not matter: SVC margins and probabilities
  are thresholded the same way, and a threshold on the timeline is a threshold
  on the window scores. Decision times never decrease along a recording.
  Causality: the decision about second t exists only at decision_s[t], when the
  window that scored it has ended. Alarm times and latencies use decision times,
  so they never use EEG recorded after the alarm.
  Ineligible windows (they touch a recording gap and their features were
  imputed) are dropped. A second is evaluable when it is annotated and an
  eligible window scores it; everything else is a gap.

Detections, with optional postprocessing (PostProcessing), in this order
  1. Smoothing (smooth = k): each window's score is replaced by the mean of the
     last k eligible windows of the same subject, itself included (k = 1: none).
     These windows all ended no later than it, so its decision time is unchanged.
  2. Thresholding: runs of consecutive evaluable seconds with score >= threshold.
     A gap second ends a run, and no run crosses subjects.
  3. Minimum duration (min_duration_s = D): runs shorter than D seconds raise no
     alarm and are dropped. A kept run's alarm is the decision time of its D-th
     second (its first second when D = 0): only then is it known to be D long.
  4. Merging (merge_gap_s = G): a kept run starting at most G unflagged seconds
     after the previous kept run of the same subject raises no new alarm; it
     joins that detection, whose alarm stays the first run's. This is a
     real-time rule (an alarm stays active for G s after its last flagged
     second). Merging never fills the gap: only flagged seconds match events or
     count as flagged background.
  The baseline is PostProcessing() = no smoothing, D = 0, G = 0.

Matching (any-overlap)
  * A reference event is detected if at least one of its seconds is a flagged
    second of a detection.
  * A detection overlapping at least one event is a true detection, otherwise a
    false alarm. A detection overlapping several events detects each of them;
    such detections are counted in n_bridging so the rule can be checked.
  * Ambiguous time: seconds marked by at least one expert but without consensus.
    It is not an event. A false alarm overlapping it is still a false alarm
    (fa_per_h) but is left out of fa_per_h_lenient.
  * An event with no evaluable second (entirely inside a gap) cannot be detected;
    it is left out of n_events and counted in n_events_unevaluable.
  * Latency of a detected event: earliest alarm time of the detections
    overlapping it minus the event onset, floored at 0 (an alarm raised before
    onset that is still active when the seizure starts counts as 0).
  * Hours: evaluable seconds / 3600, seizure time included.
  * Counting detections lets one long detection cover hours of background as a
    single false alarm: at very low thresholds whole recordings become one
    detection, sensitivity reaches 100% and FA/h falls again. background_flagged_frac
    (flagged share of evaluable seconds that are neither consensus nor
    ambiguous) shows this time cost.

Thresholds
  Curves sweep thresholds at quantiles of the model's eligible (smoothed) scores
  and choose nothing. Operating points:
    default      fixed in advance: 0.5 for probabilities, 0 for SVC margins.
    lofo_fa<X>   for each test fold, chosen on the other 4 folds' patients (their
                 held-out predictions) and applied to the test fold: scanning
                 down from the highest threshold, the lowest threshold before
                 FA/h first exceeds X. Stopping at the first excess keeps the
                 choice out of the low-threshold region above. Each fold's scores
                 come from a different fitted model, so this also shows how well
                 a threshold carries over between them.
  With --postprocess, every configuration gets its lofo threshold, and for each
  test fold the configuration with the highest other-fold sensitivity at that
  threshold is chosen (ties: lower other-fold FA/h, then the simpler
  configuration). Nothing about the test fold is used for either choice.

Outputs in --out-dir (default results/events/):
  reference_events.csv   subject_id, fold, event_id, start_s, end_s, duration_s, evaluable_s
  curves.csv             model, feature_set, fold ("all" or 0-4), quantile, threshold and the metrics
  operating_points.csv   model, feature_set, operating_point, fold ("all" or 0-4), threshold and the metrics
  per_patient.csv        the operating points per subject
  event_curves.png       sensitivity vs false alarms per hour, all patients
With --postprocess, in <out-dir>/postprocess/:
  fold_curves.parquet    counts per model, configuration, threshold and fold
  configs.csv            every configuration at its lofo thresholds, held-out results
  selected.csv           configuration and threshold chosen for each test fold
  comparison.csv         baseline vs chosen postprocessing per model and FA/h target
  postprocess_curves.png baseline vs most often chosen configuration
  postprocess_configs.png held-out sensitivity of the best configurations
"""

from __future__ import annotations

import argparse
import itertools
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np
import pandas as pd

from helsinki.labeling import CONSENSUS_MIN_VOTES, load_annotations
from helsinki.preprocessing import STRIDE_S
from modeling.common import RESULTS_DIR

OUT_DIR = RESULTS_DIR / "events"
MODELS = ["ConvLSTM", "SVC", "RF", "LogReg", "KNN"]
DEFAULT_MODELS = ["ConvLSTM", "SVC", "RF"]
MARGIN_MODELS = {"SVC"}            # decision_function scores, not probabilities
FA_TARGETS = (1.0, 0.5)            # false alarms per hour for the lofo operating points
# Dense near the top, where false alarms become rare.
QUANTILES = np.unique(np.r_[np.linspace(0, 0.98, 50), 1 - np.geomspace(0.02, 1e-4, 50)])
COUNT_COLUMNS = ["hours", "n_events", "n_events_unevaluable", "n_detected", "n_missed", "n_detections",
                 "n_false_alarms", "n_false_alarms_lenient", "n_bridging", "background_s", "flagged_background_s"]

SMOOTHING = (1, 3, 5, 7)           # moving average over the last k prediction updates; 1 = none
MERGE_GAPS_S = (0, 6, 12, 30)
MIN_DURATIONS_S = (0, 12, 18, 24)
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]   # categorical slots 1-5, fixed order


@dataclass(frozen=True, order=True)
class PostProcessing:
    """Smoothing, minimum duration and merging settings (module doc); the defaults are the baseline."""
    smooth: int = 1
    min_duration_s: int = 0
    merge_gap_s: int = 0

    @property
    def name(self) -> str:
        return f"smooth {self.smooth}, min {self.min_duration_s} s, merge {self.merge_gap_s} s"


BASELINE = PostProcessing()


# ---- reference events and timeline ------------------------------------------------

def runs(mask) -> tuple[np.ndarray, np.ndarray]:
    """(starts, ends) of the runs of True in a 1-D boolean array; ends are exclusive."""
    edges = np.diff(np.r_[0, np.asarray(mask, np.int8), 0])
    return np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)


def consensus_seconds(annotations: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(annotated, consensus, any_expert) per second from a (3, n) annotation array, as in label_windows."""
    annotated = np.isfinite(annotations).all(axis=0)
    votes = (np.where(annotated, annotations, 0) == 1).sum(axis=0)
    return annotated, votes >= CONSENSUS_MIN_VOTES, votes >= 1


def reference_events(subject_id: int, consensus: np.ndarray) -> pd.DataFrame:
    """One row per run of consecutive consensus seconds: subject_id, start_s, end_s (exclusive), duration_s."""
    start, end = runs(consensus)
    return pd.DataFrame({"subject_id": subject_id, "start_s": start, "end_s": end, "duration_s": end - start})


def smooth_scores(predictions: pd.DataFrame, k: int) -> pd.DataFrame:
    """Copy of `predictions` with each eligible window's score replaced by the mean of the
    last k eligible windows of its subject, itself included (fewer at a recording's start).

    Rows must be every window of a subject, STRIDE_S apart, so k rows back is k
    windows back. Ineligible windows neither contribute nor change (they are dropped later).
    """
    p = predictions.sort_values(["subject_id", "start_s"])
    if k == 1:
        return p
    if not (p.groupby("subject_id").start_s.diff().dropna() == STRIDE_S).all():
        raise ValueError(f"predictions must hold every window of a subject, {STRIDE_S} s apart")
    eligible = p.eligible.astype(bool)
    smoothed = (p.score.where(eligible).groupby(p.subject_id)
                .transform(lambda s: s.rolling(k, min_periods=1).mean()))
    return p.assign(score=smoothed.where(eligible, p.score))


def score_timeline(windows: pd.DataFrame, n_seconds: int) -> tuple[np.ndarray, np.ndarray]:
    """Per-second (score, decision_s) from one subject's windows; NaN / inf where no eligible window scores it.

    Second t gets the earliest-ending eligible window containing it (module doc).
    """
    w = windows[windows.eligible.astype(bool)].sort_values("end_s", ascending=False)
    start, end = w.start_s.to_numpy(), w.end_s.to_numpy()
    if not (np.all(start == np.round(start)) and np.all(end == np.round(end))):
        raise ValueError("windows must start and end on whole seconds to align with annotations")
    score = np.full(n_seconds, np.nan)
    decision = np.full(n_seconds, np.inf)
    for a, b, s in zip(start.astype(int), end.astype(int), w.score.to_numpy()):   # later windows first,
        score[a:b] = s                                                             # earlier ones overwrite
        decision[a:b] = b
    return score, decision


@dataclass
class Timeline:
    """Per-second arrays of all subjects. Each subject is followed by one non-evaluable
    separator second (same subject and fold), so no run crosses subjects and any
    subset of folds or subjects stays valid."""
    subject_id: np.ndarray
    fold: np.ndarray
    second: np.ndarray
    score: np.ndarray
    decision_s: np.ndarray
    evaluable: np.ndarray
    event: np.ndarray        # row of the events table, -1 outside events
    ambiguous: np.ndarray    # marked by an expert, but not consensus

    def subset(self, mask) -> Timeline:
        return Timeline(**{f.name: getattr(self, f.name)[mask] for f in fields(self)})


def build_timeline(predictions: pd.DataFrame, annotations: dict[int, np.ndarray]) -> tuple[Timeline, pd.DataFrame]:
    """Timeline and reference events (with fold and evaluable_s) of every subject in `predictions`."""
    parts, events, n_events = [], [], 0
    for sid, w in predictions.groupby("subject_id", sort=True):
        sid = int(sid)
        if w.fold.nunique() != 1:
            raise ValueError(f"subject {sid} is in more than one fold")
        fold = int(w.fold.iloc[0])
        ann = annotations[sid]
        n = max(ann.shape[1], int(np.ceil(w.end_s.max())))
        padded = np.full((ann.shape[0], n), np.nan)       # seconds past the annotation matrix: not annotated
        padded[:, :ann.shape[1]] = ann
        annotated, consensus, any_expert = consensus_seconds(padded)
        score, decision = score_timeline(w, n)
        ev = reference_events(sid, consensus)
        event = np.full(n, -1)
        for i, (a, b) in enumerate(zip(ev.start_s, ev.end_s)):
            event[a:b] = n_events + i
        n_events += len(ev)
        events.append(ev.assign(fold=fold))
        parts.append({"subject_id": np.full(n + 1, sid), "fold": np.full(n + 1, fold), "second": np.arange(n + 1),
                      "score": np.r_[score, np.nan], "decision_s": np.r_[decision, np.inf],
                      "evaluable": np.r_[annotated & np.isfinite(score), False], "event": np.r_[event, -1],
                      "ambiguous": np.r_[any_expert & ~consensus, False]})
    tl = Timeline(**{k: np.concatenate([p[k] for p in parts]) for k in parts[0]})
    events = pd.concat(events, ignore_index=True)
    events.insert(1, "event_id", events.groupby("subject_id").cumcount())
    events["evaluable_s"] = np.bincount(tl.event[tl.evaluable & (tl.event >= 0)], minlength=len(events))
    return tl, events[["subject_id", "fold", "event_id", "start_s", "end_s", "duration_s", "evaluable_s"]]


# ---- detection, matching and metrics ---------------------------------------------

def match(tl: Timeline, threshold, n_events: int, min_duration_s: int = 0, merge_gap_s: int = 0) -> dict:
    """Detections at `threshold` (a scalar or one value per second) matched to the reference events.

    Minimum duration and merging as in the module doc (steps 3 and 4); smoothing
    is applied to the scores before the timeline is built (smooth_scores).
    Returns arrays per detection: det_start, det_end (timeline indices of its
    first and past its last flagged second), det_alarm_s, det_n_events (events
    overlapped), det_ambiguous (overlaps ambiguous time); per event (all
    n_events): event_detected, event_alarm_s (earliest alarm of the detections
    overlapping it, inf if none); and `on`, the flagged seconds of the detections.
    """
    start, end = runs(tl.evaluable & (tl.score >= threshold))
    need = max(min_duration_s, 1)
    keep = end - start >= need
    start, end = start[keep], end[keep]
    alarm = tl.decision_s[start + need - 1]             # decision times never decrease within a run

    new = np.r_[True, (start[1:] - end[:-1] > merge_gap_s)
                | (tl.subject_id[start[1:]] != tl.subject_id[start[:-1]])][:len(start)]
    group = np.cumsum(new) - 1                          # detection of each kept run
    first = np.flatnonzero(new)
    last = np.r_[first[1:], len(start)][:len(first)] - 1

    delta = np.zeros(len(tl.score) + 1, np.int64)
    delta[start] += 1
    delta[end] -= 1
    on = np.cumsum(delta)[:-1] > 0
    marker = np.zeros(len(on), np.int64)
    marker[start] = 1
    run_of = np.cumsum(marker) - 1                      # kept run of each second, valid where `on`

    idx = np.flatnonzero(on & (tl.event >= 0))
    n = max(n_events, 1)
    key = np.unique(group[run_of[idx]] * n + tl.event[idx])        # (detection, event) pairs
    det_of, event_of = key // n, key % n
    det_alarm = alarm[first]
    event_alarm = np.full(n_events, np.inf)
    np.minimum.at(event_alarm, event_of, det_alarm[det_of])
    amb = np.flatnonzero(on & tl.ambiguous)
    return {"det_start": start[first], "det_end": end[last], "det_alarm_s": det_alarm,
            "det_n_events": np.bincount(det_of, minlength=len(first)),
            "det_ambiguous": np.bincount(group[run_of[amb]], minlength=len(first)) > 0,
            "event_detected": np.isfinite(event_alarm), "event_alarm_s": event_alarm, "on": on}


def events_present(tl: Timeline, n_events: int) -> np.ndarray:
    """Boolean per event: it lies in this (possibly subset) timeline."""
    present = np.zeros(n_events, bool)
    present[tl.event[tl.event >= 0]] = True
    return present


def event_latencies(events: pd.DataFrame, m: dict, present: np.ndarray) -> np.ndarray:
    """Latency (s) of each detected, evaluable event in `present`."""
    detected = m["event_detected"] & present & (events.evaluable_s.to_numpy() > 0)
    return np.maximum(0, m["event_alarm_s"][detected] - events.start_s.to_numpy()[detected])


def summarize(tl: Timeline, events: pd.DataFrame, m: dict, present: np.ndarray | None = None) -> dict:
    """Counts and metrics of one match() result over the subjects in `tl`."""
    present = events_present(tl, len(events)) if present is None else present
    evaluable_event = present & (events.evaluable_s.to_numpy() > 0)
    detected = m["event_detected"] & evaluable_event
    latency = event_latencies(events, m, present)
    fa = m["det_n_events"] == 0
    hours = tl.evaluable.sum() / 3600
    background = tl.evaluable & (tl.event < 0) & ~tl.ambiguous
    background_s, flagged_background_s = int(background.sum()), int((background & m["on"]).sum())
    n_events, n_detected = int(evaluable_event.sum()), int(detected.sum())
    return {"hours": hours, "n_events": n_events, "n_events_unevaluable": int((present & ~evaluable_event).sum()),
            "n_detected": n_detected, "n_missed": n_events - n_detected,
            "sensitivity": n_detected / n_events if n_events else np.nan,
            "n_detections": len(fa), "n_false_alarms": int(fa.sum()),
            "fa_per_h": fa.sum() / hours if hours else np.nan,
            "n_false_alarms_lenient": int((fa & ~m["det_ambiguous"]).sum()),
            "fa_per_h_lenient": (fa & ~m["det_ambiguous"]).sum() / hours if hours else np.nan,
            "n_bridging": int((m["det_n_events"] > 1).sum()),
            "background_s": background_s, "flagged_background_s": flagged_background_s,
            "background_flagged_frac": flagged_background_s / background_s if background_s else np.nan,
            "latency_median_s": float(np.median(latency)) if len(latency) else np.nan,
            "latency_mean_s": float(np.mean(latency)) if len(latency) else np.nan}


def fold_counts(tl: Timeline, events: pd.DataFrame, m: dict) -> pd.DataFrame:
    """COUNT_COLUMNS per fold (index) of one match() result; a fold's row equals summarize() on that fold."""
    folds = np.unique(tl.fold)
    size = int(folds.max()) + 1

    def count(weights, fold):
        return np.bincount(fold, weights=np.asarray(weights, float), minlength=size)[folds]

    ev_fold = events.fold.to_numpy()
    present = events_present(tl, len(events))
    evaluable_event = present & (events.evaluable_s.to_numpy() > 0)
    det_fold = tl.fold[m["det_start"]]
    fa = m["det_n_events"] == 0
    background = tl.evaluable & (tl.event < 0) & ~tl.ambiguous
    out = pd.DataFrame({
        "hours": count(tl.evaluable, tl.fold) / 3600,
        "n_events": count(evaluable_event, ev_fold),
        "n_events_unevaluable": count(present & ~evaluable_event, ev_fold),
        "n_detected": count(m["event_detected"] & evaluable_event, ev_fold),
        "n_detections": count(np.ones(len(fa)), det_fold),
        "n_false_alarms": count(fa, det_fold),
        "n_false_alarms_lenient": count(fa & ~m["det_ambiguous"], det_fold),
        "n_bridging": count(m["det_n_events"] > 1, det_fold),
        "background_s": count(background, tl.fold),
        "flagged_background_s": count(background & m["on"], tl.fold)}, index=pd.Index(folds, name="fold"))
    out["n_missed"] = out.n_events - out.n_detected
    return out[COUNT_COLUMNS]


def ratios(counts: pd.DataFrame) -> pd.DataFrame:
    """Sensitivity, false alarms per hour and flagged background share recomputed from summed counts."""
    return counts.assign(sensitivity=counts.n_detected / counts.n_events,
                         fa_per_h=counts.n_false_alarms / counts.hours,
                         fa_per_h_lenient=counts.n_false_alarms_lenient / counts.hours,
                         background_flagged_frac=counts.flagged_background_s / counts.background_s)


def curve(tl: Timeline, events: pd.DataFrame, thresholds, quantiles=None) -> pd.DataFrame:
    """summarize() at every threshold."""
    present = events_present(tl, len(events))
    rows = [{"threshold": t, **summarize(tl, events, match(tl, t, len(events)), present)} for t in thresholds]
    out = pd.DataFrame(rows)
    if quantiles is not None:
        out.insert(0, "quantile", quantiles)
    return out


def scan_down(counts: pd.DataFrame, fa_target: float) -> pd.Series:
    """Row of `counts` (one per threshold) at the last threshold, scanning down from the highest,
    before FA/h first exceeds fa_target; threshold inf, no detections, if the highest already does."""
    c = ratios(counts).sort_values("threshold", ascending=False)
    ok = np.cumprod(c.fa_per_h.to_numpy() <= fa_target).astype(bool)   # True until the first excess
    if ok.any():
        return c[ok].iloc[-1]
    return pd.Series({"threshold": np.inf, "sensitivity": 0.0, "fa_per_h": 0.0})


def lofo_choice(fold_curves: pd.DataFrame, fa_target: float) -> pd.DataFrame:
    """Per test fold (index): threshold, other_sensitivity and other_fa_per_h chosen on the other folds.

    `fold_curves` has one row per (fold, threshold) with COUNT_COLUMNS; the other
    folds' counts are summed per threshold and scanned with scan_down().
    """
    rows = {}
    for fold in sorted(fold_curves.fold.unique()):
        other = fold_curves[fold_curves.fold != fold].groupby("threshold")[COUNT_COLUMNS].sum().reset_index()
        best = scan_down(other, fa_target)
        rows[int(fold)] = {"threshold": float(best.threshold), "other_sensitivity": float(best.sensitivity),
                           "other_fa_per_h": float(best.fa_per_h)}
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis("fold")


def lofo_thresholds(fold_curves: pd.DataFrame, fa_target: float) -> dict[int, float]:
    """Per test fold, the threshold chosen on the other folds' summed counts (lofo_choice)."""
    return lofo_choice(fold_curves, fa_target).threshold.to_dict()


def per_patient(tl: Timeline, events: pd.DataFrame, m: dict, threshold_of_fold: dict[int, float]) -> pd.DataFrame:
    """One row per subject: hours, events, detected, false alarms, latency."""
    subjects = np.unique(tl.subject_id)
    hours = pd.Series(tl.subject_id[tl.evaluable]).value_counts().reindex(subjects, fill_value=0) / 3600
    det = pd.DataFrame({"subject_id": tl.subject_id[m["det_start"]], "fa": m["det_n_events"] == 0})
    ev = events.assign(evaluable=events.evaluable_s > 0,
                       detected=m["event_detected"] & (events.evaluable_s > 0),
                       latency_s=np.maximum(0, m["event_alarm_s"] - events.start_s))
    ev = ev[ev.subject_id.isin(subjects)]
    folds = pd.Series(tl.fold, index=tl.subject_id).groupby(level=0).first()
    out = pd.DataFrame({"subject_id": subjects, "fold": folds.reindex(subjects).to_numpy()})
    out["threshold"] = out.fold.map(threshold_of_fold)
    out["hours"] = hours.to_numpy()
    out["n_events"] = ev[ev.evaluable].groupby("subject_id").size().reindex(subjects, fill_value=0).to_numpy()
    out["n_detected"] = ev.groupby("subject_id").detected.sum().reindex(subjects, fill_value=0).to_numpy()
    out["n_missed"] = out.n_events - out.n_detected
    out["n_detections"] = det.groupby("subject_id").size().reindex(subjects, fill_value=0).to_numpy()
    out["n_false_alarms"] = det.groupby("subject_id").fa.sum().reindex(subjects, fill_value=0).to_numpy()
    out["fa_per_h"] = out.n_false_alarms / out.hours
    out["latency_median_s"] = ev[ev.detected].groupby("subject_id").latency_s.median().reindex(subjects).to_numpy()
    return out


# ---- baseline ---------------------------------------------------------------------

def evaluate_model(tl: Timeline, events: pd.DataFrame, default_threshold: float, fa_targets=FA_TARGETS):
    """Curves (all patients and per fold), operating points and per-patient rows of one model."""
    # Unique thresholds: tied scores (RF, KNN) would otherwise repeat rows, and lofo sums rows per threshold.
    thresholds, first = np.unique(np.quantile(tl.score[tl.evaluable], QUANTILES), return_index=True)
    quantiles = QUANTILES[first]
    curves = [curve(tl, events, thresholds, quantiles).assign(fold="all")]
    for fold in np.unique(tl.fold):
        curves.append(curve(tl.subset(tl.fold == fold), events, thresholds, quantiles).assign(fold=int(fold)))
    curves = pd.concat(curves, ignore_index=True)

    folds = [int(f) for f in np.unique(tl.fold)]
    operating = {"default": dict.fromkeys(folds, default_threshold)}
    for target in fa_targets:
        operating[f"lofo_fa{target:g}"] = lofo_thresholds(curves[curves.fold != "all"], target)

    points, patients = [], []
    for name, threshold_of_fold in operating.items():
        per_second = np.array([threshold_of_fold[int(f)] for f in folds])[np.searchsorted(folds, tl.fold)]
        m = match(tl, per_second, len(events))
        points.append({"operating_point": name, "fold": "all", "threshold": np.nan, **summarize(tl, events, m)})
        for fold in folds:
            sub = tl.fold == fold
            m_fold = match(tl.subset(sub), threshold_of_fold[fold], len(events))
            points.append({"operating_point": name, "fold": fold, "threshold": threshold_of_fold[fold],
                           **summarize(tl.subset(sub), events, m_fold)})
        patients.append(per_patient(tl, events, m, threshold_of_fold).assign(operating_point=name))
    return curves, pd.DataFrame(points), pd.concat(patients, ignore_index=True)


# ---- postprocessing experiment ----------------------------------------------------

def postprocess_grid(smoothing=SMOOTHING, min_durations=MIN_DURATIONS_S, merge_gaps=MERGE_GAPS_S):
    return [PostProcessing(k, d, g) for k, d, g in itertools.product(smoothing, min_durations, merge_gaps)]


def postprocess_fold_curves(timelines: dict[int, Timeline], events: pd.DataFrame,
                            configs: list[PostProcessing]) -> pd.DataFrame:
    """Counts per (configuration, threshold, fold); thresholds at QUANTILES of each smoothing's scores."""
    rows = []
    for k, tl in timelines.items():
        thresholds = np.unique(np.quantile(tl.score[tl.evaluable], QUANTILES))
        for cfg in (c for c in configs if c.smooth == k):
            for t in thresholds:
                m = match(tl, t, len(events), cfg.min_duration_s, cfg.merge_gap_s)
                rows.append(fold_counts(tl, events, m).reset_index()
                            .assign(smooth=k, min_duration_s=cfg.min_duration_s, merge_gap_s=cfg.merge_gap_s,
                                    threshold=t))
    return pd.concat(rows, ignore_index=True)


def evaluate_assignment(timelines: dict[int, Timeline], events: pd.DataFrame,
                        assignment: dict[int, tuple[PostProcessing, float]]) -> dict:
    """Held-out results when test fold f uses assignment[f] = (configuration, threshold)."""
    counts, latencies = [], []
    for fold, (cfg, threshold) in assignment.items():
        tl = timelines[cfg.smooth]
        tl = tl.subset(tl.fold == fold)
        m = match(tl, threshold, len(events), cfg.min_duration_s, cfg.merge_gap_s)
        counts.append(fold_counts(tl, events, m))
        latencies.append(event_latencies(events, m, events_present(tl, len(events))))
    total = ratios(pd.concat(counts).sum().to_frame().T).iloc[0].to_dict()
    latency = np.concatenate(latencies)
    return {**total, "latency_median_s": float(np.median(latency)) if len(latency) else np.nan}


def postprocess_experiment(predictions: pd.DataFrame, annotations: dict[int, np.ndarray],
                           configs: list[PostProcessing], fa_targets=FA_TARGETS):
    """fold curves, per-configuration held-out results, per-fold choices and the comparison of one model."""
    timelines = {}
    for k in sorted({c.smooth for c in configs}):
        timelines[k], events = build_timeline(smooth_scores(predictions, k), annotations)
    fold_curves = postprocess_fold_curves(timelines, events, configs)
    keys = ["smooth", "min_duration_s", "merge_gap_s"]

    config_rows, selected_rows, comparison = [], [], []
    for target in fa_targets:
        choices = {}
        for cfg in configs:
            fc = fold_curves[(fold_curves[keys] == [cfg.smooth, cfg.min_duration_s, cfg.merge_gap_s]).all(axis=1)]
            choices[cfg] = lofo_choice(fc, target)
            held_out = evaluate_assignment(timelines, events,
                                           {f: (cfg, t) for f, t in choices[cfg].threshold.items()})
            config_rows.append({"fa_target": target, **dict(zip(keys, [cfg.smooth, cfg.min_duration_s,
                                                                       cfg.merge_gap_s])),
                                "config": cfg.name, "other_sensitivity_mean": choices[cfg].other_sensitivity.mean(),
                                **held_out})

        assignment = {}
        for fold in choices[configs[0]].index:
            ranked = sorted(configs, key=lambda c: (-choices[c].other_sensitivity[fold],
                                                    choices[c].other_fa_per_h[fold], c))
            cfg = ranked[0]
            assignment[fold] = (cfg, choices[cfg].threshold[fold])
            selected_rows.append({"fa_target": target, "fold": fold, "config": cfg.name,
                                  **dict(zip(keys, [cfg.smooth, cfg.min_duration_s, cfg.merge_gap_s])),
                                  "threshold": choices[cfg].threshold[fold],
                                  "other_sensitivity": choices[cfg].other_sensitivity[fold],
                                  "other_fa_per_h": choices[cfg].other_fa_per_h[fold]})
        baseline = {f: (BASELINE, t) for f, t in choices[BASELINE].threshold.items()}
        for name, a in [("baseline", baseline), ("postprocessed", assignment)]:
            comparison.append({"fa_target": target, "method": name, **evaluate_assignment(timelines, events, a)})
    return fold_curves, pd.DataFrame(config_rows), pd.DataFrame(selected_rows), pd.DataFrame(comparison)


# ---- plotting ---------------------------------------------------------------------

def _style(ax, surface, grid, text_muted):
    ax.set_facecolor(surface)
    ax.grid(True, color=grid, linewidth=0.8, zorder=0)
    ax.tick_params(colors=text_muted)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def _trimmed(c: pd.DataFrame) -> pd.DataFrame:
    """Curve rows from the highest threshold down to the FA/h peak (module doc), FA/h > 0, for log axes."""
    c = c[c.threshold >= c.threshold[c.fa_per_h.idxmax()]]
    return c[c.fa_per_h > 0].sort_values("threshold", ascending=False)


def plot_curves(curves: pd.DataFrame, points: pd.DataFrame, out_path: Path, fa_target: float = 1.0) -> None:
    """Sensitivity vs false alarms per hour on all patients, one line per model, lofo point marked."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from modeling.plot_results import GRID, SURFACE, TEXT, TEXT_MUTED

    fig, ax = plt.subplots(figsize=(8, 5), facecolor=SURFACE)
    _style(ax, SURFACE, GRID, TEXT_MUTED)
    lofo = f"lofo_fa{fa_target:g}"
    for i, ((model, feature_set), c) in enumerate(curves[curves.fold == "all"].groupby(["model", "feature_set"],
                                                                                       sort=False)):
        c = _trimmed(c)
        label = f"{model} {feature_set}"
        p = points[(points.model == model) & (points.feature_set == feature_set) & (points.fold == "all")
                   & (points.operating_point == lofo)]
        if len(p):
            label += f"  (lofo: {100 * p.sensitivity.iloc[0]:.0f}% at {p.fa_per_h.iloc[0]:.2f}/h)"
            ax.plot(p.fa_per_h, 100 * p.sensitivity, "o", markersize=8, color=COLORS[i],
                    markeredgecolor=SURFACE, markeredgewidth=2, zorder=3)
        ax.plot(c.fa_per_h, 100 * c.sensitivity, color=COLORS[i], linewidth=2, label=label, zorder=2)
    ax.axvline(fa_target, color=TEXT_MUTED, linestyle="--", linewidth=1, zorder=1)
    ax.set_xscale("log")
    ax.set_xlim(0.05, 100)
    ax.set_ylim(0, 100)
    ax.set_xlabel("False alarms per hour (log scale)", color=TEXT)
    ax.set_ylabel("Seizure events detected (%)", color=TEXT)
    ax.set_title("Event-level detection, raw thresholding, all 79 patients (held-out predictions)",
                 color=TEXT, loc="left", fontsize=11)
    ax.legend(loc="upper left", frameon=False, fontsize=9, labelcolor=TEXT)
    fig.text(0.01, 0.01, f"Lines: threshold sweep down to the FA/h peak. Dots: threshold chosen on the other folds "
             f"for <= {fa_target:g} FA/h (lofo), applied to each held-out fold.", fontsize=7.5, color=TEXT_MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(out_path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def plot_postprocess_curves(fold_curves: pd.DataFrame, selected: pd.DataFrame, comparison: pd.DataFrame,
                            out_path: Path, fa_target: float = 1.0) -> None:
    """Per model: all-patient curve of the baseline and of the configuration chosen most often, held-out points."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from modeling.plot_results import GRID, SURFACE, TEXT, TEXT_MUTED

    keys = ["smooth", "min_duration_s", "merge_gap_s"]
    models = list(dict.fromkeys(fold_curves.model))
    fig, axes = plt.subplots(1, len(models), figsize=(4.2 * len(models), 4.4), facecolor=SURFACE, sharey=True,
                             squeeze=False)
    for i, (ax, model) in enumerate(zip(axes[0], models)):
        _style(ax, SURFACE, GRID, TEXT_MUTED)
        fc = fold_curves[fold_curves.model == model]
        sel = selected[(selected.model == model) & (selected.fa_target == fa_target)]
        chosen = PostProcessing(*sel[keys].value_counts().index[0])
        cmp = comparison[(comparison.model == model) & (comparison.fa_target == fa_target)].set_index("method")
        for cfg, color, style, method in [(BASELINE, TEXT_MUTED, "--", "baseline"),
                                          (chosen, COLORS[i], "-", "postprocessed")]:
            c = fc[(fc[keys] == [cfg.smooth, cfg.min_duration_s, cfg.merge_gap_s]).all(axis=1)]
            c = _trimmed(ratios(c.groupby("threshold")[COUNT_COLUMNS].sum().reset_index()))
            p = cmp.loc[method]
            label = ("baseline" if method == "baseline" else f"{cfg.name}") + \
                f"\nheld out: {100 * p.sensitivity:.0f}% at {p.fa_per_h:.2f}/h"
            ax.plot(c.fa_per_h, 100 * c.sensitivity, style, color=color, linewidth=2, label=label, zorder=2)
            ax.plot(p.fa_per_h, 100 * p.sensitivity, "o", markersize=8, color=color, markeredgecolor=SURFACE,
                    markeredgewidth=2, zorder=3)
        ax.axvline(fa_target, color=TEXT_MUTED, linestyle=":", linewidth=1, zorder=1)
        ax.set_xscale("log")
        ax.set_xlim(0.05, 30)
        ax.set_ylim(0, 100)
        ax.set_title(f"{model} set2", color=TEXT, loc="left", fontsize=11)
        ax.set_xlabel("False alarms per hour (log scale)", color=TEXT)
        ax.legend(loc="upper left", frameon=False, fontsize=7.5, labelcolor=TEXT)
    axes[0][0].set_ylabel("Seizure events detected (%)", color=TEXT)
    fig.text(0.01, 0.01, "Lines: all-patient threshold sweep (descriptive). Dots: held-out result, configuration "
             f"and threshold chosen on the other 4 folds for <= {fa_target:g} FA/h. Solid line: configuration "
             "chosen most often across folds.", fontsize=7.5, color=TEXT_MUTED)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(out_path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def plot_postprocess_configs(configs: pd.DataFrame, out_path: Path, fa_target: float = 1.0, top: int = 10) -> None:
    """Per model: held-out sensitivity of the `top` configurations and the baseline, at lofo thresholds."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from modeling.plot_results import GRID, SURFACE, TEXT, TEXT_MUTED

    models = list(dict.fromkeys(configs.model))
    fig, axes = plt.subplots(1, len(models), figsize=(4.6 * len(models), 4.8), facecolor=SURFACE, sharex=True,
                             squeeze=False)
    for i, (ax, model) in enumerate(zip(axes[0], models)):
        _style(ax, SURFACE, GRID, TEXT_MUTED)
        ax.grid(False, axis="y")
        c = configs[(configs.model == model) & (configs.fa_target == fa_target)]
        base = c[c.config == BASELINE.name]
        rows = pd.concat([c.nlargest(top, "sensitivity"), base]).drop_duplicates("config").iloc[::-1]
        colors = [TEXT_MUTED if name == BASELINE.name else COLORS[i] for name in rows.config]
        y = np.arange(len(rows))
        ax.barh(y, 100 * rows.sensitivity, color=colors, height=0.7, zorder=2)
        for yi, (s, fa) in enumerate(zip(rows.sensitivity, rows.fa_per_h)):
            ax.text(100 * s + 0.5, yi, f"{100 * s:.0f}%  {fa:.2f}/h", va="center", fontsize=7, color=TEXT_MUTED)
        ax.set_yticks(y, [("baseline" if n == BASELINE.name else n) for n in rows.config], fontsize=7.5,
                      color=TEXT)
        ax.set_title(f"{model} set2", color=TEXT, loc="left", fontsize=11)
        ax.set_xlabel(f"Held-out sensitivity at <= {fa_target:g} FA/h (%)", color=TEXT)
    axes[0][0].set_xlim(0, 60)
    fig.text(0.01, 0.01, "Each configuration's threshold chosen on the other 4 folds. Ranking configurations by "
             "these held-out values is itself a selection; the headline result uses per-fold choices.",
             fontsize=7.5, color=TEXT_MUTED)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(out_path, dpi=150, facecolor=SURFACE, bbox_inches="tight")   # long tick labels
    plt.close(fig)


# ---- command line -----------------------------------------------------------------

def load_all_annotations(subject_ids) -> dict[int, np.ndarray]:
    return {int(s): load_annotations(int(s)) for s in subject_ids}


def run_baseline(args) -> None:
    annotations, all_curves, all_points, all_patients = {}, [], [], []
    for model in args.models:
        for feature_set in args.sets:
            pred = pd.read_parquet(args.in_dir / f"predictions_{model}_{feature_set}.parquet")
            annotations.update(load_all_annotations(set(pred.subject_id.unique()) - set(annotations)))
            tl, events = build_timeline(pred, annotations)
            default = 0.0 if model in MARGIN_MODELS else 0.5
            curves, points, patients = evaluate_model(tl, events, default)
            key = {"model": model, "feature_set": feature_set}
            all_curves.append(curves.assign(**key))
            all_points.append(points.assign(**key))
            all_patients.append(patients.assign(**key))
            print(f"{model} {feature_set}: {len(events)} reference events, {tl.evaluable.sum() / 3600:.1f} evaluable h",
                  flush=True)

    events.to_csv(args.out_dir / "reference_events.csv", index=False)
    front = ["model", "feature_set"]
    curves = pd.concat(all_curves, ignore_index=True)
    points = pd.concat(all_points, ignore_index=True)
    patients = pd.concat(all_patients, ignore_index=True)
    curves[front + [c for c in curves if c not in front]].to_csv(args.out_dir / "curves.csv", index=False)
    points[front + [c for c in points if c not in front]].to_csv(args.out_dir / "operating_points.csv", index=False)
    patients = patients[front + ["operating_point"] + [c for c in patients if c not in front + ["operating_point"]]]
    patients.to_csv(args.out_dir / "per_patient.csv", index=False)
    plot_curves(curves, points, args.out_dir / "event_curves.png")

    show = ["model", "feature_set", "operating_point", "sensitivity", "n_detected", "n_events", "fa_per_h",
            "fa_per_h_lenient", "latency_median_s", "n_bridging"]
    print("\n" + points[points.fold == "all"][show].round(3).to_string(index=False))
    print(f"\nsaved {args.out_dir}")


def run_postprocess(args) -> None:
    out_dir = args.out_dir / "postprocess"
    out_dir.mkdir(parents=True, exist_ok=True)
    configs = postprocess_grid(args.smoothing, args.min_durations, args.merge_gaps)
    if BASELINE not in configs:
        raise SystemExit("the grid must include the baseline (smoothing 1, min duration 0, merge gap 0)")
    annotations, results = {}, {"fold_curves": [], "configs": [], "selected": [], "comparison": []}
    for model in args.models:
        for feature_set in args.sets:
            pred = pd.read_parquet(args.in_dir / f"predictions_{model}_{feature_set}.parquet")
            annotations.update(load_all_annotations(set(pred.subject_id.unique()) - set(annotations)))
            print(f"{model} {feature_set}: {len(configs)} configurations ...", flush=True)
            for name, df in zip(results, postprocess_experiment(pred, annotations, configs, args.fa_targets)):
                results[name].append(df.assign(model=model, feature_set=feature_set))

    front = ["model", "feature_set"]
    out = {name: pd.concat(dfs, ignore_index=True) for name, dfs in results.items()}
    out = {name: df[front + [c for c in df if c not in front]] for name, df in out.items()}
    out["fold_curves"].to_parquet(out_dir / "fold_curves.parquet", index=False)
    for name in ["configs", "selected", "comparison"]:
        out[name].to_csv(out_dir / f"{name}.csv", index=False)
    plot_postprocess_curves(out["fold_curves"], out["selected"], out["comparison"],
                            out_dir / "postprocess_curves.png", args.fa_targets[0])
    plot_postprocess_configs(out["configs"], out_dir / "postprocess_configs.png", args.fa_targets[0])

    show = ["model", "fa_target", "method", "sensitivity", "n_detected", "n_events", "fa_per_h", "latency_median_s",
            "background_flagged_frac"]
    print("\n" + out["comparison"][show].round(4).to_string(index=False))
    sel = out["selected"]
    print("\n" + sel[["model", "fa_target", "fold", "config", "threshold", "other_sensitivity"]].round(3)
          .to_string(index=False))
    print(f"\nsaved {out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS, choices=MODELS)
    parser.add_argument("--sets", nargs="+", default=["set2"], choices=["set1", "set2"])
    parser.add_argument("--in-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--postprocess", action="store_true", help="run the postprocessing grid instead")
    parser.add_argument("--smoothing", type=int, nargs="+", default=list(SMOOTHING))
    parser.add_argument("--min-durations", type=int, nargs="+", default=list(MIN_DURATIONS_S))
    parser.add_argument("--merge-gaps", type=int, nargs="+", default=list(MERGE_GAPS_S))
    parser.add_argument("--fa-targets", type=float, nargs="+", default=list(FA_TARGETS))
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (run_postprocess if args.postprocess else run_baseline)(args)


if __name__ == "__main__":
    main()
