"""Reference-annotation protocols for event-level evaluation: our 2-of-3 rule and all-3 alternatives.

Used by the Phase 1 analyses (modeling/phase1_*.py). modeling.events is reused
unchanged: a protocol only changes which seconds are reference events, which are
ambiguous, which false alarms count and which hours form the denominator.
Detections, smoothing, minimum duration, merging and matching are identical.

Protocols
  majority   ours (modeling.events): a second is seizure when >= 2 of 3 experts
             mark it; every run is an event; a false alarm overlaps no event;
             hours = all evaluable seconds. Reproduces modeling.events exactly.
  unanimous  all 3 experts, otherwise our rules: seconds marked by 1-2 experts are
             ambiguous; false alarms and hours as in majority.
  published  the scoring rules of the published Helsinki SVM (Tapani et al. 2019,
             github.com/ktapani/Neonatal_Seizure_Detection, compute_results_NJS.m):
             events are runs of all-3 seconds lasting >= 10 s (shorter all-3 runs
             become ambiguous, as they are dropped from the reference but still
             marked by experts); a false alarm overlaps no second marked by any
             expert (our fa_per_h_lenient); hours exclude seconds marked by 1-2
             experts. Their non-causal postprocessing (centred smoothing, scores
             aligned to epoch starts, 23 s collar) is not reproduced: detections
             here stay causal. One small difference remains: their union of
             expert marks also drops runs < 10 s, so a detection touching only
             such a run is a false alarm there and not here.

Every protocol keeps "evaluable" as in modeling.events (annotated by all three
experts and scored by an eligible window), so detections are the same in all of
them; only the reference and the counting change.

Counts. protocol_fold_counts() is modeling.events.fold_counts() plus
hours_agreed (evaluable seconds marked by no expert or by all three, i.e. not
ambiguous; for majority, not marked by exactly one expert). as_scan_counts()
puts the protocol's false-alarm count and hours into the n_false_alarms and hours
columns, so modeling.events.scan_down / lofo_choice choose thresholds on the
protocol's own FA/h without any change.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from modeling.events import COUNT_COLUMNS, Timeline, fold_counts, runs, score_timeline

PROTOCOL_COUNT_COLUMNS = COUNT_COLUMNS + ["hours_agreed"]


@dataclass(frozen=True)
class Protocol:
    name: str
    min_votes: int                 # experts needed for a seizure second
    min_event_s: int = 0           # shorter runs are ambiguous, not events
    fa_lenient: bool = False       # a false alarm must also miss every expert-marked second
    hours_agreed: bool = False     # FA/h denominator excludes ambiguous seconds


MAJORITY = Protocol("majority", 2)
UNANIMOUS = Protocol("unanimous", 3)
PUBLISHED = Protocol("published", 3, min_event_s=10, fa_lenient=True, hours_agreed=True)
PROTOCOLS = {p.name: p for p in (MAJORITY, UNANIMOUS, PUBLISHED)}


def protocol_seconds(annotations: np.ndarray, protocol: Protocol) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(annotated, reference, ambiguous) per second from a (3, n) annotation array."""
    annotated = np.isfinite(annotations).all(axis=0)
    votes = (np.where(annotated, annotations, 0) == 1).sum(axis=0)
    reference = votes >= protocol.min_votes
    if protocol.min_event_s > 1:
        start, end = runs(reference)
        reference = np.zeros_like(reference)
        for a, b in zip(start, end):
            if b - a >= protocol.min_event_s:
                reference[a:b] = True
    return annotated, reference, (votes >= 1) & ~reference


def build_protocol_timeline(predictions: pd.DataFrame, annotations: dict[int, np.ndarray],
                            protocol: Protocol) -> tuple[Timeline, pd.DataFrame]:
    """modeling.events.build_timeline() with the protocol's reference events and ambiguous seconds."""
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
        annotated, reference, ambiguous = protocol_seconds(padded, protocol)
        score, decision = score_timeline(w, n)
        start, end = runs(reference)
        ev = pd.DataFrame({"subject_id": sid, "start_s": start, "end_s": end, "duration_s": end - start})
        event = np.full(n, -1)
        for i, (a, b) in enumerate(zip(start, end)):
            event[a:b] = n_events + i
        n_events += len(ev)
        events.append(ev.assign(fold=fold))
        parts.append({"subject_id": np.full(n + 1, sid), "fold": np.full(n + 1, fold), "second": np.arange(n + 1),
                      "score": np.r_[score, np.nan], "decision_s": np.r_[decision, np.inf],
                      "evaluable": np.r_[annotated & np.isfinite(score), False], "event": np.r_[event, -1],
                      "ambiguous": np.r_[ambiguous, False]})
    tl = Timeline(**{k: np.concatenate([p[k] for p in parts]) for k in parts[0]})
    events = pd.concat(events, ignore_index=True)
    events.insert(1, "event_id", events.groupby("subject_id").cumcount())
    events["evaluable_s"] = np.bincount(tl.event[tl.evaluable & (tl.event >= 0)], minlength=len(events))
    return tl, events[["subject_id", "fold", "event_id", "start_s", "end_s", "duration_s", "evaluable_s"]]


def hours_agreed_by_fold(tl: Timeline) -> pd.Series:
    """Evaluable, non-ambiguous hours per fold (index); does not depend on threshold or postprocessing."""
    keep = tl.evaluable & ~tl.ambiguous
    folds = np.unique(tl.fold)
    hours = np.bincount(tl.fold[keep], minlength=int(folds.max()) + 1)[folds] / 3600
    return pd.Series(hours, index=pd.Index(folds, name="fold"), name="hours_agreed")


def protocol_fold_counts(tl: Timeline, events: pd.DataFrame, m: dict) -> pd.DataFrame:
    """modeling.events.fold_counts() plus hours_agreed."""
    return fold_counts(tl, events, m).join(hours_agreed_by_fold(tl))[PROTOCOL_COUNT_COLUMNS]


def as_scan_counts(counts: pd.DataFrame, protocol: Protocol) -> pd.DataFrame:
    """Copy whose n_false_alarms and hours are the protocol's, for modeling.events.scan_down / lofo_choice."""
    out = counts.copy()
    if protocol.fa_lenient:
        out["n_false_alarms"] = counts.n_false_alarms_lenient
    if protocol.hours_agreed:
        out["hours"] = counts.hours_agreed
    return out


def protocol_metrics(counts: pd.DataFrame | pd.Series, protocol: Protocol) -> dict:
    """Summed counts (one row, or a frame summed over its rows) as metrics under every definition.

    fa_per_h:          false alarms overlapping no reference event / all evaluable hours (ours)
    fa_per_h_lenient:  false alarms overlapping no expert-marked second / all evaluable hours
    fa_per_h_agreed:   false alarms overlapping no expert-marked second / hours_agreed (published)
    fa_per_h_protocol: the protocol's own definition (one of the above)
    """
    c = counts.sum() if isinstance(counts, pd.DataFrame) else counts
    c = {k: float(v) for k, v in c.items() if k in PROTOCOL_COUNT_COLUMNS}

    def div(a, b):
        return a / b if b else np.nan

    fa = c["n_false_alarms_lenient"] if protocol.fa_lenient else c["n_false_alarms"]
    hours = c["hours_agreed"] if protocol.hours_agreed else c["hours"]
    return {**c, "sensitivity": div(c["n_detected"], c["n_events"]),
            "fa_per_h": div(c["n_false_alarms"], c["hours"]),
            "fa_per_h_lenient": div(c["n_false_alarms_lenient"], c["hours"]),
            "fa_per_h_agreed": div(c["n_false_alarms_lenient"], c["hours_agreed"]),
            "fa_per_h_protocol": div(fa, hours), "n_false_alarms_protocol": fa, "hours_protocol": hours,
            "background_flagged_frac": div(c["flagged_background_s"], c["background_s"])}
