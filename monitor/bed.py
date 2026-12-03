"""One monitored patient: saved held-out T-BD scores replayed as if they were arriving live, with the T-BD-S3
postprocessing (3-window smoothing; minimum duration, merge gap and threshold selected per held-out fold).

A window's score becomes available LOOKAHEAD_S after the window ends, because the zero-phase preprocessing
filters used up to 1.75 s of later EEG (FINAL_EVALUATION.md, section 7). Whenever a window becomes available,
the frozen postprocessing in modeling.events (past-only smoothing, threshold, minimum duration, merge gap) is
rerun on all windows available so far and nothing later. A rerun takes about 2.5 ms, so no incremental
detector is needed, and the alarms are by construction those of the frozen detector.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd

from modeling.common import RESULTS_DIR
from modeling.events import PostProcessing, build_timeline, match, smooth_scores
from modeling.protocols import MAJORITY

PREDICTIONS = RESULTS_DIR / "temporal_c1" / "predictions" / "predictions_T-BD.parquet"
SELECTION = RESULTS_DIR / "tbd_s3_profile" / "selected.csv"
FA_TARGET = 1.0
LOOKAHEAD_S = 1.75
DEMO_PATIENTS = (3, 36, 78, 27, 17, 75, 13, 16, 66)


def load_selection() -> dict[int, tuple[PostProcessing, float]]:
    """T-BD-S3's cross-fitted selection, majority reference, 1 FA/h: {fold: (postprocessing, threshold)}."""
    sel = pd.read_csv(SELECTION)
    sel = sel[(sel.model == "T-BD-S3") & (sel.protocol == MAJORITY.name) & (sel.fa_target == FA_TARGET)]
    return {int(r.fold): (PostProcessing(int(r.smooth), int(r.min_duration_s), int(r.merge_gap_s)), float(r.threshold))
            for r in sel.itertuples()}


def load_beds(subject_ids) -> dict[int, Bed]:
    """One bed per patient, each with the postprocessing and threshold selected for its held-out fold."""
    # Labels are dropped: nothing downstream of here may see them.
    predictions = pd.read_parquet(PREDICTIONS, columns=["subject_id", "start_s", "end_s", "eligible", "score", "fold"])
    selection = load_selection()
    beds = {}
    for subject_id in subject_ids:
        windows = predictions[predictions.subject_id == subject_id]
        if windows.empty:
            raise ValueError(f"no T-BD predictions for patient {subject_id}")
        config, threshold = selection[int(windows.fold.iloc[0])]
        beds[subject_id] = Bed(subject_id, windows, config, threshold)
    return beds


class Bed:
    def __init__(self, subject_id: int, windows: pd.DataFrame, config: PostProcessing, threshold: float):
        self.subject_id = subject_id
        self.windows = windows.sort_values("start_s").reset_index(drop=True)
        self.fold = int(self.windows.fold.iloc[0])
        self.config = config
        self.threshold = threshold
        self.duration_s = float(self.windows.end_s.iloc[-1])
        self.n_available = 0
        self.scores = []                # [window end_s, smoothed score or None if ineligible]
        self.alarms = []                # in notification order; the index is the alarm id
        self._alarm_by_start = {}

    @property
    def completed(self) -> bool:
        return self.n_available == len(self.windows)

    def advance(self, replay_s: float) -> None:
        """Process, one at a time and in order, every window whose score exists at replay time `replay_s`."""
        ends = self.windows.end_s.to_numpy()
        while not self.completed and ends[self.n_available] + LOOKAHEAD_S <= replay_s:
            self.n_available += 1
            self._detect()
            if self.completed:
                # No later window can extend a detection once the recording has ended.
                for alarm in self.alarms:
                    alarm["ongoing"] = False

    def acknowledge(self, alarm_id: int) -> None:
        alarm = self.alarms[alarm_id]
        if alarm["acknowledged_at"] is None:
            alarm["acknowledged_at"] = time.time()

    def _detect(self) -> None:
        available = smooth_scores(self.windows.iloc[:self.n_available], self.config.smooth)
        latest = available.iloc[-1]
        latest_end_s = float(latest.end_s)
        self.scores.append([latest_end_s, float(latest.score) if latest.eligible else None])

        # Every second is passed as annotated and seizure-free, so only the scores decide.
        n_seconds = int(latest_end_s)
        timeline, _ = build_timeline(available, {self.subject_id: np.zeros((3, n_seconds))})
        found = match(timeline, self.threshold, 0, self.config.min_duration_s, self.config.merge_gap_s)

        for first, past_last, evidence_s in zip(found["det_start"], found["det_end"], found["det_alarm_s"]):
            start_s = int(timeline.second[first])
            alarm = self._alarm_by_start.get(start_s)
            # A detection keeps its first second as more data arrives (later runs within the merge gap only
            # extend it), so the start identifies it and an extended detection never notifies again. A new
            # detection is confirmed by the window just processed, so evidence_s == latest_end_s: never backdated.
            if alarm is None:
                alarm = {"id": len(self.alarms), "start_s": start_s, "evidence_s": float(evidence_s),
                         "notified_s": latest_end_s + LOOKAHEAD_S, "notified_at": time.time(),
                         "acknowledged_at": None}
                self.alarms.append(alarm)
                self._alarm_by_start[start_s] = alarm
            alarm["end_s"] = int(timeline.second[past_last - 1]) + 1
            # Ongoing while a run starting now could still merge into it. A run that starts inside the gap but is
            # confirmed only later reopens this same alarm without a new notification, as in the frozen detector.
            alarm["ongoing"] = latest_end_s - alarm["end_s"] <= self.config.merge_gap_s
