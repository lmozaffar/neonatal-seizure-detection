"""Short-seizure postprocessing rules and the loss classifier. Pure functions: no file access.

Exploratory and patient-cross-fitted, NOT strictly nested: see modeling.short_postprocess.

Every rule ends in the unchanged modeling.events.match(), so event matching, false alarms and
hours are the Phase 2 definitions. Windows are 12 s long, 6 s apart, and a window scores its
newest seconds on the timeline (modeling.events.score_timeline).

Frozen candidates (FROZEN_RULES_SHA256 pins them; every one ends with the 30 s alarm merge):
  k-of-n          KN1 2-of-3 and KN2 3-of-5 windows, on raw scores
  merge first     MF1 gap 12 s, >= 2 windows; MF2 gap 6 s, >= 3 windows, on raw scores
  short smoothing S1-S4: k = 2 or 3, minimum 0 or 12 s
  channel first   CF1-CF4 (C1 only): k = 2 or 3, minimum 0 or 12 s
A1 has 8 candidates (no channel scores) and C1 has 12.

Persistence rules, on the 6 s window grid. A window is "on" if its score reaches the threshold
and it has at least one evaluable second; an ineligible window is off but occupies its grid slot.
  k-of-n       an on window fires if at least k on windows lie in the last n grid slots, itself
               included. Every on window in a firing window's span is kept.
  merge first  on windows whose grid gap holds at most gap_windows off slots form a chain; a chain
               of at least min_windows on windows is kept. Duration counts flagged windows, not the
               merged span, so "101" can never pass where "111" fails. MF1 is identical to 2-of-4.
Gaps are never filled: only kept on windows are flagged. A kept window is known at the later of its
own decision time and the decision time of the window that first satisfied the rule, so an alarm
never uses EEG recorded after it (filter look-ahead aside, modeling.events).

Loss classification: LOSS_CATEGORIES, first match wins (classify_loss).
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
from dataclasses import dataclass

import numpy as np
import pandas as pd

from helsinki.preprocessing import STRIDE_S
from modeling.error_analysis import background_scores, percentile_of
from modeling.events import PostProcessing, Timeline, match, runs, smooth_scores

ALARM_MERGE_S = 30
SHORT_S = 60
FRAGMENT_GAP_S = 12

PHASE2, K_OF_N, MERGE_FIRST, SHORT_SMOOTHING, CHANNEL_FIRST = ("phase2", "k_of_n", "merge_first", "short_smoothing",
                                                               "channel_first")
FAMILIES = (K_OF_N, MERGE_FIRST, SHORT_SMOOTHING, CHANNEL_FIRST)
PERSISTENCE = (K_OF_N, MERGE_FIRST)

LOSS_CATEGORIES = ("detected", "fragmented", "removed_by_min_duration", "crossing_after_seizure_end",
                   "raw_crossing_removed_by_smoothing", "raw_never_crossing", "other")


@dataclass(frozen=True, order=True)
class Rule:
    rule_id: str
    family: str
    smooth: int = 1
    min_duration_s: int = 0
    merge_gap_s: int = ALARM_MERGE_S
    k: int = 0
    n: int = 0
    gap_windows: int = 0
    min_windows: int = 0

    @property
    def source(self) -> tuple[str, int]:
        """The score this rule thresholds: ("smooth", k) or ("channel", k)."""
        return ("channel", self.smooth) if self.family == CHANNEL_FIRST else ("smooth", self.smooth)


def phase2_rule(cfg: PostProcessing, rule_id: str = "R0") -> Rule:
    return Rule(rule_id, PHASE2, cfg.smooth, cfg.min_duration_s, cfg.merge_gap_s)


def rule_from_dict(values: dict) -> Rule:
    return Rule(**values)


def _smoothing_rules(prefix: str, family: str) -> tuple[Rule, ...]:
    settings = ((2, 0), (2, 12), (3, 0), (3, 12))
    return tuple(Rule(f"{prefix}{i}", family, k, d) for i, (k, d) in enumerate(settings, 1))


COMMON_RULES = (Rule("KN1", K_OF_N, k=2, n=3), Rule("KN2", K_OF_N, k=3, n=5),
                Rule("MF1", MERGE_FIRST, gap_windows=2, min_windows=2), Rule("MF2", MERGE_FIRST, gap_windows=1, min_windows=3),
                *_smoothing_rules("S", SHORT_SMOOTHING))
CHANNEL_RULES = _smoothing_rules("CF", CHANNEL_FIRST)
RULE_SETS = {"A1": COMMON_RULES, "C1": COMMON_RULES + CHANNEL_RULES}
FROZEN_RULES_SHA256 = "bdd6e2ef59dc6dcdbe94b4367a8c618e54721aa5530c5bfb1cb91b25d42d95af"


def ruleset_sha256(rule_sets: dict = RULE_SETS) -> str:
    text = json.dumps({arm: [dataclasses.astuple(r) for r in rules] for arm, rules in sorted(rule_sets.items())}, sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()


# ---- per-channel smoothing ------------------------------------------------------------

def channel_first_frame(predictions: pd.DataFrame, channel_scores: np.ndarray, k: int) -> pd.DataFrame:
    """Copy of `predictions`, sorted like smooth_scores, with each eligible window's score replaced by the
    maximum, over the channels scored in that window, of the channel's mean over its last k grid slots.

    `channel_scores` is (n_windows, n_channels), row-aligned with `predictions`, NaN where not scored.
    Trailing only; ineligible windows neither contribute nor change. With one channel this is smooth_scores.
    """
    scores = np.asarray(channel_scores, float)
    if len(scores) != len(predictions):
        raise ValueError("channel scores are not row-aligned with the predictions")
    order = np.lexsort((predictions.start_s.to_numpy(), predictions.subject_id.to_numpy()))
    p = predictions.iloc[order]
    scores = scores[order].copy()
    if not (p.groupby("subject_id").start_s.diff().dropna() == STRIDE_S).all():
        raise ValueError(f"predictions must hold every window of a subject, {STRIDE_S} s apart")
    eligible = p.eligible.to_numpy(bool)
    scores[~eligible] = np.nan
    current = np.isfinite(scores)
    if not current[eligible].any(axis=1).all():
        raise ValueError("an eligible window has no channel score")
    subject = p.subject_id.to_numpy()
    edges = np.r_[0, np.flatnonzero(subject[1:] != subject[:-1]) + 1, len(subject)]
    out = p.score.to_numpy(float).copy()
    for a, b in zip(edges[:-1], edges[1:]):
        x = scores[a:b]
        total, count = np.zeros(x.shape), np.zeros(x.shape)
        for lag in range(k):
            if lag >= len(x):
                break
            shifted = x[:len(x) - lag]
            finite = np.isfinite(shifted)
            total[lag:] += np.where(finite, shifted, 0.0)
            count[lag:] += finite
        with np.errstate(invalid="ignore", divide="ignore"):
            mean = total / count
        best = np.where(current[a:b], mean, -np.inf).max(axis=1)
        rows = eligible[a:b]
        out[a:b][rows] = best[rows]
    return p.assign(score=out)


def score_frame(predictions: pd.DataFrame, source: tuple[str, int], channel_scores=None) -> pd.DataFrame:
    kind, k = source
    if kind == "smooth":
        return smooth_scores(predictions, k)
    if channel_scores is None:
        raise ValueError("channel-first rules need channel scores")
    return channel_first_frame(predictions, channel_scores, k)


# ---- persistence rules ----------------------------------------------------------------

@dataclass
class WindowIndex:
    """One entry per window present on a timeline, in timeline order."""
    first: np.ndarray          # timeline index of the window's first scored second
    end: np.ndarray            # one past its last scored second
    subject: np.ndarray
    position: np.ndarray       # grid slot within the subject
    decision: np.ndarray
    score: np.ndarray
    has_evaluable: np.ndarray
    second_window: np.ndarray  # per timeline second: its window, or -1


def window_index(tl: Timeline) -> WindowIndex:
    n = len(tl.score)
    finite = np.isfinite(tl.decision_s)
    with np.errstate(invalid="ignore"):
        change = np.r_[True, (tl.decision_s[1:] != tl.decision_s[:-1]) | (tl.subject_id[1:] != tl.subject_id[:-1])]
    changes = np.flatnonzero(change)
    first = changes[finite[changes]]
    end = np.r_[changes, n][np.searchsorted(changes, first) + 1]
    marker = np.zeros(n, np.int64)
    marker[first] = 1
    second_window = np.where(finite, np.cumsum(marker) - 1, -1)
    subject = tl.subject_id[first]
    decision = tl.decision_s[first]
    position = np.zeros(len(first), np.int64)
    if len(first):
        starts = np.flatnonzero(np.r_[True, subject[1:] != subject[:-1]])
        origin = np.repeat(decision[starts], np.diff(np.r_[starts, len(first)]))
        position = np.rint((decision - origin) / STRIDE_S).astype(np.int64)
    evaluable = np.bincount(second_window[finite & tl.evaluable], minlength=len(first)) > 0
    return WindowIndex(first, end, subject, position, decision, tl.score[first], evaluable, second_window)


def _merge_first_known(index: WindowIndex, on: np.ndarray, rule: Rule, known: np.ndarray) -> None:
    pos, subject = index.position[on], index.subject[on]
    new = np.r_[True, (np.diff(pos) - 1 > rule.gap_windows) | (np.diff(subject) != 0)]
    chain = np.cumsum(new) - 1
    firsts = np.flatnonzero(new)
    keep = np.bincount(chain)[chain] >= rule.min_windows
    alarm = index.decision[on[firsts[chain[keep]] + rule.min_windows - 1]]
    known[on[keep]] = np.maximum(index.decision[on[keep]], alarm)


def _k_of_n_known(index: WindowIndex, on: np.ndarray, rule: Rule, known: np.ndarray) -> None:
    k, n = rule.k, rule.n
    if len(on) < k:
        return
    pos, subject = index.position[on], index.subject[on]
    fires = np.zeros(len(on), bool)
    lag = k - 1
    fires[lag:] = (subject[lag:] == subject[:len(on) - lag]) & (pos[lag:] - pos[:len(on) - lag] < n)
    fired = np.flatnonzero(fires)
    if not len(fired):
        return
    big = int(pos.max()) + n + 2
    key = subject.astype(np.int64) * big + pos
    span_start = np.searchsorted(key, key[fired] - n + 1, side="left")
    nearest = np.searchsorted(fired, np.arange(len(on)))
    valid = np.flatnonzero(nearest < len(fired))
    covered = valid[span_start[nearest[valid]] <= valid]
    alarm = index.decision[on[fired[nearest[covered]]]]
    known[on[covered]] = np.maximum(index.decision[on[covered]], alarm)


def persistence_known(index: WindowIndex, threshold: float, rule: Rule) -> np.ndarray:
    """Per window: the time it is known to be kept by the rule (inf if never)."""
    if rule.family not in PERSISTENCE:
        raise ValueError(f"{rule.rule_id} is not a persistence rule")
    known = np.full(len(index.first), np.inf)
    with np.errstate(invalid="ignore"):
        on = np.flatnonzero(index.has_evaluable & (index.score >= threshold))
    if len(on):
        (_k_of_n_known if rule.family == K_OF_N else _merge_first_known)(index, on, rule, known)
    return known


def flagged_timeline(tl: Timeline, index: WindowIndex, known_by_window: np.ndarray) -> Timeline:
    """Timeline for match(): score 1 on kept evaluable seconds, decision_s = each run's earliest known time.
    Gives modeling.dual_threshold.combined_timeline() without its per-run loop."""
    known = np.full(len(tl.score), np.inf)
    selected = tl.evaluable & (index.second_window >= 0)
    known[selected] = known_by_window[index.second_window[selected]]
    flagged = np.isfinite(known)
    decision = np.full(len(known), np.inf)
    start, end = runs(flagged)
    if len(start):
        earliest = np.minimum.reduceat(known, start)
        marker = np.zeros(len(known), np.int64)
        marker[start] = 1
        decision[flagged] = earliest[np.cumsum(marker)[flagged] - 1]
    return dataclasses.replace(tl, score=flagged.astype(float), decision_s=decision)


def rule_match(tl: Timeline, rule: Rule, threshold: float, n_events: int, index: WindowIndex | None = None) -> dict:
    """modeling.events.match() result of a rule. Counts must be taken on `tl`; they never read its scores."""
    if rule.family not in PERSISTENCE:
        return match(tl, threshold, n_events, rule.min_duration_s, rule.merge_gap_s)
    index = window_index(tl) if index is None else index
    return match(flagged_timeline(tl, index, persistence_known(index, threshold, rule)), 0.5, n_events, 0, rule.merge_gap_s)


# ---- loss classification --------------------------------------------------------------

def _late_windows(tl: Timeline, index: WindowIndex, subject: int, end_s: int, k: int, threshold: float) -> np.ndarray:
    """Windows of the subject at or above threshold, influenced by the event, scoring only seconds after it
    and no second of another reference event. Decision time in [end_s + 6, end_s + 6 (k - 1) + 12)."""
    with np.errstate(invalid="ignore"):
        candidates = np.flatnonzero((index.subject == subject) & (index.decision >= end_s + STRIDE_S)
                                    & (index.decision < end_s + STRIDE_S * (k - 1) + 12) & (index.score >= threshold)
                                    & index.has_evaluable)
    keep = [w for w in candidates
            if tl.second[index.first[w]] >= end_s
            and (tl.event[index.first[w]:index.end[w]][tl.evaluable[index.first[w]:index.end[w]]] < 0).all()]
    return np.asarray(keep, np.int64)


def _link_runs(start: np.ndarray, end: np.ndarray, subject: np.ndarray) -> np.ndarray:
    """Chain id per threshold run: consecutive runs of a subject at most FRAGMENT_GAP_S apart share a chain."""
    if not len(start):
        return np.empty(0, np.int64)
    return np.cumsum(np.r_[True, (start[1:] - end[:-1] > FRAGMENT_GAP_S) | (subject[1:] != subject[:-1])]) - 1


def classify_loss(raw: Timeline, smoothed: Timeline, events: pd.DataFrame, cfg: PostProcessing, threshold: float) -> pd.DataFrame:
    """One row per evaluable event on these timelines (same seconds, usually one fold), with its LOSS_CATEGORIES entry.

    With S_in, R_in, S_late and R_late as defined in the approved plan, first match wins:
      detected, then fragmented (S_in, >= 2 linked runs overlapping the event, total >= minimum), then
      removed_by_min_duration (S_in), crossing_after_seizure_end (S_late), raw_crossing_removed_by_smoothing (R_in),
      raw_never_crossing (no signal), other (only R_late: a raw crossing after the event that smoothing removed).
    """
    k, n_events = cfg.smooth, len(events)
    m = match(smoothed, threshold, n_events, cfg.min_duration_s, cfg.merge_gap_s)
    raw_index, smooth_index = window_index(raw), window_index(smoothed)
    on_threshold = smoothed.evaluable & (smoothed.score >= threshold)
    start, end = runs(on_threshold)
    run_subject = smoothed.subject_id[start] if len(start) else np.empty(0, int)
    chain = _link_runs(start, end, run_subject)

    false_alarm = np.zeros(len(smoothed.score) + 1, np.int64)
    fa = m["det_n_events"] == 0
    np.add.at(false_alarm, m["det_start"][fa], 1)
    np.add.at(false_alarm, m["det_end"][fa], -1)
    in_false_alarm = (np.cumsum(false_alarm)[:-1] > 0) & m["on"]

    background = background_scores(raw)
    rows = []
    for row in np.flatnonzero((events.evaluable_s.to_numpy() > 0) & np.isin(events.index.to_numpy(), smoothed.event)):
        e = events.loc[row]
        seconds = np.flatnonzero(smoothed.event == row)
        inside = seconds[smoothed.evaluable[seconds]]
        first, stop = seconds[0], seconds[-1] + 1
        subject, end_s = int(e.subject_id), int(e.end_s)
        with np.errstate(invalid="ignore"):
            s_in, r_in = bool((smoothed.score[inside] >= threshold).any()), bool((raw.score[inside] >= threshold).any())
        late_s = _late_windows(smoothed, smooth_index, subject, end_s, k, threshold)
        late_r = _late_windows(raw, raw_index, subject, end_s, 1, threshold)
        s_late, r_late = len(late_s) > 0, len(late_r) > 0
        detected = bool(m["event_detected"][row])

        overlapping = np.flatnonzero((start < stop) & (end > first)) if len(start) else np.empty(0, np.int64)
        fragmented, chain_rescue = False, False
        if s_in and not detected and cfg.min_duration_s > 0:
            flagged = end - start
            for c in np.unique(chain[overlapping]):
                linked = overlapping[chain[overlapping] == c]
                if len(linked) >= 2 and flagged[linked].sum() >= cfg.min_duration_s:
                    fragmented = True
                members = np.flatnonzero(chain == c)
                if len(members) >= 2 and flagged[members].sum() >= cfg.min_duration_s:
                    chain_rescue = True

        if detected:
            category = "detected"
        elif fragmented:
            category = "fragmented"
        elif s_in:
            category = "removed_by_min_duration"
        elif s_late:
            category = "crossing_after_seizure_end"
        elif r_in:
            category = "raw_crossing_removed_by_smoothing"
        elif not r_late:
            category = "raw_never_crossing"
        else:
            category = "other"

        late_seconds = np.concatenate([np.arange(smooth_index.first[w], smooth_index.end[w]) for w in late_s]) if s_late \
            else np.empty(0, np.int64)
        peak = float(np.nanmax(raw.score[inside])) if len(inside) else np.nan
        pct = float(percentile_of(background, [peak])[0]) if len(background) and np.isfinite(peak) else np.nan
        band = ">= p99" if pct >= 0.99 else "p90-p99" if pct >= 0.90 else "< p90"
        rows.append({"event_row": int(row), "subject_id": subject, "fold": int(e.fold), "start_s": int(e.start_s), "end_s": end_s,
                     "duration_s": int(e.duration_s), "smooth": k, "min_duration_s": cfg.min_duration_s,
                     "merge_gap_s": cfg.merge_gap_s, "threshold": threshold, "detected": detected, "s_in": s_in, "r_in": r_in,
                     "s_late": s_late, "r_late": r_late, "category": category,
                     "reason": "raw_crossing_after_event_only" if category == "other" else "",
                     "chain_rescue_possible": chain_rescue, "late_run_kept": bool(m["on"][late_seconds].any()),
                     "late_false_alarm": bool(in_false_alarm[late_seconds].any()), "raw_peak": peak, "raw_peak_pct": pct,
                     "raw_band": band})
    return pd.DataFrame(rows)
