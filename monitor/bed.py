"""One monitored patient: saved held-out T-BD scores replayed as if they were arriving live, with the T-BD-S3
postprocessing (3-window smoothing; minimum duration, merge gap and threshold selected per held-out fold).

A window's score becomes available LOOKAHEAD_S after the window ends, because the zero-phase preprocessing
filters used up to 1.75 s of later EEG (FINAL_EVALUATION.md, section 7). Whenever a window becomes available,
the frozen postprocessing in modeling.events (past-only smoothing, threshold, minimum duration, merge gap) is
rerun on all windows available so far and nothing later. A rerun takes about 2.5 ms, so no incremental
detector is needed, and the alarms are by construction those of the frozen detector.

Alarm presets: three of the saved cross-fitted T-BD-S3 operating points (majority reference). They share the
postprocessing (smoothing, minimum duration, merge gap) and differ only in each fold's threshold. Changing a
bed's preset reruns the same causal detection at the new threshold on the scores available at that moment; it
never looks ahead and never retrains.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd

from modeling.common import RESULTS_DIR
from modeling.events import PostProcessing, build_timeline, match, smooth_scores
from modeling.protocols import MAJORITY

PREDICTIONS = RESULTS_DIR / "temporal_c1" / "predictions" / "predictions_T-BD.parquet"
# Per-channel T-BD scores, row-aligned with PREDICTIONS; a window's score is the maximum over its scored channels.
CHANNEL_SCORES = RESULTS_DIR / "temporal_c1" / "predictions" / "channel_scores_T-BD.npy"
N_DRIVING_CHANNELS = 3
SELECTION = RESULTS_DIR / "tbd_s3_profile" / "selected.csv"
OPERATING_POINTS = RESULTS_DIR / "tbd_s3_profile" / "operating_points.csv"
MODEL = "T-BD-S3"
LOOKAHEAD_S = 1.75
# (key, label, saved FA/h target). There is no 2 FA/h target in tbd_s3_profile; 1.75 is the loosest.
PRESETS = (("fewer", "Fewer alarms", 0.5), ("balanced", "Balanced", 1.0), ("more", "Catch more", 1.75))
DEFAULT_PRESET = "balanced"
FA_TARGET = dict((key, target) for key, _, target in PRESETS)[DEFAULT_PRESET]
DEMO_PATIENTS = (3, 36, 78, 27, 17, 75, 13, 16, 66)


def load_selection(fa_target: float = FA_TARGET) -> dict[int, tuple[PostProcessing, float]]:
    """T-BD-S3's cross-fitted selection, majority reference, at one saved FA/h target: {fold: (postprocessing, threshold)}."""
    sel = pd.read_csv(SELECTION)
    sel = sel[(sel.model == MODEL) & (sel.protocol == MAJORITY.name) & np.isclose(sel.fa_target, fa_target)]
    if sel.empty:
        raise ValueError(f"no {MODEL} majority selection at {fa_target} FA/h in {SELECTION}")
    return {int(r.fold): (PostProcessing(int(r.smooth), int(r.min_duration_s), int(r.merge_gap_s)), float(r.threshold))
            for r in sel.itertuples()}


def load_presets() -> dict[str, dict[int, tuple[PostProcessing, float]]]:
    """{preset key: {fold: (postprocessing, threshold)}}; the postprocessing must be the same for every preset."""
    presets = {key: load_selection(target) for key, _, target in PRESETS}
    for fold, (config, _) in presets[DEFAULT_PRESET].items():
        if any(selection[fold][0] != config for selection in presets.values()):
            raise ValueError(f"fold {fold}: the presets differ in postprocessing, not only in threshold")
    return presets


def preset_figures() -> list[dict]:
    """Label, target and retrospective figures of each preset, read from operating_points.csv.

    A figure that is missing from the file is None (shown as "not yet computed"); nothing is filled in.
    """
    ops = pd.read_csv(OPERATING_POINTS) if OPERATING_POINTS.exists() else pd.DataFrame()
    figures = []
    for key, label, target in PRESETS:
        row = {}
        if not ops.empty:
            hit = ops[(ops.model == MODEL) & (ops.protocol == MAJORITY.name) & np.isclose(ops.fa_target, target)]
            row = hit.iloc[0].to_dict() if len(hit) == 1 else {}

        def get(column):
            value = row.get(column)
            return None if value is None or pd.isna(value) else float(value)

        figures.append({"key": key, "label": label, "fa_target": target, "fa_per_h": get("fa_per_h"),
                        "sensitivity": get("sensitivity"), "sensitivity_ci_low": get("sensitivity_ci_low"),
                        "sensitivity_ci_high": get("sensitivity_ci_high"), "n_detected": get("n_detected"),
                        "n_events": get("n_events"), "label_note": row.get("label")})
    return figures


def load_beds(subject_ids, preset: str = DEFAULT_PRESET) -> dict[int, Bed]:
    """One bed per patient, with each preset's postprocessing and threshold selected for its held-out fold."""
    # Labels are dropped: nothing downstream of here may see them.
    predictions = pd.read_parquet(PREDICTIONS, columns=["subject_id", "start_s", "end_s", "eligible", "score", "fold"])
    presets = load_presets()
    channel_scores = np.load(CHANNEL_SCORES, mmap_mode="r") if CHANNEL_SCORES.exists() else None
    if channel_scores is not None and len(channel_scores) != len(predictions):
        raise ValueError(f"{CHANNEL_SCORES} is not row-aligned with {PREDICTIONS}")
    beds = {}
    for subject_id in subject_ids:
        windows = predictions[predictions.subject_id == subject_id]
        if windows.empty:
            raise ValueError(f"no T-BD predictions for patient {subject_id}")
        fold = int(windows.fold.iloc[0])
        channels = None
        if channel_scores is not None:
            channels = np.asarray(channel_scores[windows.sort_values("start_s").index.to_numpy()], dtype=float)
            best = np.where(np.isfinite(channels), channels, -np.inf).max(axis=1)
            scored = np.isfinite(best)
            if not np.allclose(best[scored], windows.sort_values("start_s").score.to_numpy()[scored]):
                raise ValueError(f"patient {subject_id}: channel scores do not reproduce the window scores")
        beds[subject_id] = Bed(subject_id, windows, {key: sel[fold] for key, sel in presets.items()}, preset, channels)
    return beds


class Bed:
    def __init__(self, subject_id: int, windows: pd.DataFrame, presets: dict[str, tuple[PostProcessing, float]],
                 preset: str = DEFAULT_PRESET, channel_scores: np.ndarray | None = None):
        self.subject_id = subject_id
        self.channel_scores = channel_scores    # (window, channel), in the order of self.windows; NaN = not scored
        self.windows = windows.sort_values("start_s").reset_index(drop=True)
        self.fold = int(self.windows.fold.iloc[0])
        self.presets = presets          # {preset key: (postprocessing, threshold)} for this bed's fold
        self.preset = preset
        self.config, self.threshold = presets[preset]
        self.duration_s = float(self.windows.end_s.iloc[-1])
        self.n_available = 0
        self.scores = []                # [window end_s, smoothed score or None if ineligible]
        self.alarms = []                # in notification order; the index is the alarm id
        self._alarm_by_start = {}       # detections of the current preset that are (or continue) an alarm
        self._silent_starts = set()     # detections that had already ended when the preset was changed

    def set_preset(self, preset: str) -> None:
        """Switch to another preset's threshold from now on, using only the scores available now.

        Alarms already raised stay in the history and are closed. At the new threshold, a detection that had
        already ended before the change is not notified (it is over); one that is still ongoing is notified now
        unless it overlaps an existing alarm, which it then continues. Later detections notify as usual.
        """
        if preset == self.preset:
            return
        self.preset = preset
        self.config, self.threshold = self.presets[preset]
        old = self._alarm_by_start
        self._alarm_by_start, self._silent_starts = {}, set()
        for alarm in self.alarms:
            alarm["ongoing"] = False
        if self.n_available == 0:
            return
        available = smooth_scores(self.windows.iloc[:self.n_available], self.config.smooth)
        latest_end_s = float(available.end_s.iloc[-1])
        for start_s, end_s, evidence_s in self._match(available, latest_end_s):
            if latest_end_s - end_s > self.config.merge_gap_s:
                self._silent_starts.add(start_s)
                continue
            # An ongoing detection that overlaps an existing alarm is the same event: it continues that alarm
            # (the nurse was already told) instead of notifying a second time.
            same = [alarm for alarm in old.values() if alarm["start_s"] < end_s and start_s < alarm["end_s"]]
            if same:
                self._alarm_by_start[start_s] = min(same, key=lambda alarm: alarm["start_s"])
        self._update_alarms(available, latest_end_s)
        if self.completed:
            for alarm in self.alarms:
                alarm["ongoing"] = False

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

    def signal(self) -> dict:
        """Signal status from the windows available so far: usable, and if not, since when.

        A window without a score is ineligible: a recording gap or a window with no usable channel (the
        `unusable` quality flag is a subset of these). Quiet output during such a stretch is not reassurance.
        """
        if not self.scores:
            return {"usable": None, "bad_since_s": None}
        if self.scores[-1][1] is not None:
            return {"usable": True, "bad_since_s": None}
        good = [end_s for end_s, score in self.scores if score is not None]
        return {"usable": False, "bad_since_s": good[-1] if good else 0.0}

    def above_threshold(self) -> bool:
        return bool(self.scores) and self.scores[-1][1] is not None and self.scores[-1][1] >= self.threshold

    def driving_channels(self, alarm: dict) -> list[tuple[int, float]]:
        """Channels with the highest mean raw T-BD score over the alarm's windows that have arrived so far."""
        if self.channel_scores is None:
            return []
        starts = self.windows.start_s.to_numpy()[:self.n_available]
        ends = self.windows.end_s.to_numpy()[:self.n_available]
        rows = self.channel_scores[:self.n_available][(ends > alarm["start_s"]) & (starts < alarm["end_s"])]
        if not np.isfinite(rows).any():
            return []
        with np.errstate(all="ignore"):
            mean = np.nanmean(rows, axis=0)
        order = [i for i in np.argsort(-np.nan_to_num(mean, nan=-np.inf)) if np.isfinite(mean[i])]
        return [(int(i), float(mean[i])) for i in order[:N_DRIVING_CHANNELS]]

    def acknowledge(self, alarm_id: int) -> None:
        alarm = self.alarms[alarm_id]
        if alarm["acknowledged_at"] is None:
            alarm["acknowledged_at"] = time.time()

    def _detect(self) -> None:
        available = smooth_scores(self.windows.iloc[:self.n_available], self.config.smooth)
        latest = available.iloc[-1]
        latest_end_s = float(latest.end_s)
        self.scores.append([latest_end_s, float(latest.score) if latest.eligible else None])

        self._update_alarms(available, latest_end_s)

    def _match(self, available: pd.DataFrame, latest_end_s: float) -> list[tuple[int, int, float]]:
        """(start_s, end_s, evidence_s) of each detection of the frozen postprocessing on the available windows."""
        # Every second is passed as annotated and seizure-free, so only the scores decide.
        n_seconds = int(latest_end_s)
        timeline, _ = build_timeline(available, {self.subject_id: np.zeros((3, n_seconds))})
        found = match(timeline, self.threshold, 0, self.config.min_duration_s, self.config.merge_gap_s)
        return [(int(timeline.second[first]), int(timeline.second[past_last - 1]) + 1, float(evidence_s))
                for first, past_last, evidence_s in zip(found["det_start"], found["det_end"], found["det_alarm_s"])]

    def _update_alarms(self, available: pd.DataFrame, latest_end_s: float) -> None:
        for start_s, end_s, evidence_s in self._match(available, latest_end_s):
            if start_s in self._silent_starts:
                continue
            alarm = self._alarm_by_start.get(start_s)
            # A detection keeps its first second as more data arrives (later runs within the merge gap only
            # extend it), so the start identifies it and an extended detection never notifies again. A new
            # detection is confirmed by the window just processed, so evidence_s == latest_end_s: never backdated.
            if alarm is None:
                alarm = {"id": len(self.alarms), "start_s": start_s, "evidence_s": evidence_s,
                         "notified_s": latest_end_s + LOOKAHEAD_S, "notified_at": time.time(),
                         "acknowledged_at": None, "preset": self.preset, "feedback": None}
                self.alarms.append(alarm)
                self._alarm_by_start[start_s] = alarm
            alarm["end_s"] = end_s
            # Ongoing while a run starting now could still merge into it. A run that starts inside the gap but is
            # confirmed only later reopens this same alarm without a new notification, as in the frozen detector.
            alarm["ongoing"] = latest_end_s - alarm["end_s"] <= self.config.merge_gap_s
