"""NICU seizure monitoring station (research prototype): simulated real-time replay of the T-BD-S3 detector.

Monitoring starts when the server starts and runs until every recording has ended.

    .venv/bin/python -m monitor.server                          # demo patients, http://localhost:8000
    .venv/bin/python -m monitor.server --speed 10               # accelerated replay for demonstrations
    .venv/bin/python -m monitor.server --patients 3 36 78 --port 8001
"""

from __future__ import annotations

import argparse
import json
import threading
import time
from functools import partial
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np

from helsinki.paths import RAW_DIR
from monitor.bed import DEFAULT_PRESET, DEMO_PATIENTS, PRESETS, Bed, load_beds, preset_figures
from monitor.eeg import CHANNELS, DISPLAY_FS, load_display_eeg

STATIC_DIR = Path(__file__).parent / "static"
# Nurse feedback on alarms (true seizure / false alarm). Local only: data/ is never committed.
FEEDBACK_LOG = Path(__file__).resolve().parents[1] / "data" / "monitor_feedback.jsonl"
VERDICTS = ("true_seizure", "false_alarm")
TICK_S = 0.2
CARD_CHANNELS = [CHANNELS.index("C3-P3"), CHANNELS.index("C4-P4")]  # the usual neonatal two-channel montage
CARD_EEG_S = 10
SCORE_WINDOW_S = 600
SHIFT_H = 8
FIGURES = ("fa_per_h", "sensitivity", "sensitivity_ci_low", "sensitivity_ci_high")


def as_json_list(values: np.ndarray) -> list:
    """Rounded values with NaN as None (JSON has no NaN)."""
    return np.where(np.isnan(values), None, np.round(values.astype(float), 1)).tolist()


class Station:
    """Replay clock shared by all beds. It runs on its own thread, so viewing one patient never pauses the others."""

    def __init__(self, beds: dict[int, Bed], eeg: dict[int, np.ndarray | None], speed: float):
        self.beds = beds
        self.eeg = eeg
        self.speed = speed
        self.lock = threading.Lock()
        self.replay_s = 0.0
        self.presets = preset_figures()
        self.labels = {key: label for key, label, _ in PRESETS}
        self.unit_default = DEFAULT_PRESET
        self.overrides = {subject_id: None for subject_id in beds}     # None = use the unit default
        self.settings_log = []
        # Display names in station order; the EEG record number stays visible next to them.
        self.bed_numbers = {subject_id: i + 1 for i, subject_id in enumerate(beds)}

    def run(self) -> None:
        last = time.monotonic()
        while True:
            time.sleep(TICK_S)
            now = time.monotonic()
            with self.lock:
                self.replay_s += (now - last) * self.speed
                for bed in self.beds.values():
                    bed.advance(self.replay_s)
            last = now

    def acknowledge(self, subject_id: int, alarm_id: int) -> None:
        with self.lock:
            self.beds[subject_id].acknowledge(alarm_id)

    def set_preset(self, subject_id: int | None, preset: str | None) -> None:
        """Unit default (subject_id None) or one patient's override (preset None = use the unit default)."""
        with self.lock:
            if subject_id is None:
                if preset not in self.labels:
                    raise ValueError(f"unknown preset {preset!r}")
                if preset == self.unit_default:
                    return
                change = f"Unit default: {self.labels[self.unit_default]} \u2192 {self.labels[preset]}"
                self.unit_default = preset
            else:
                if subject_id not in self.beds:
                    raise KeyError(f"unknown patient {subject_id}")
                if preset is not None and preset not in self.labels:
                    raise ValueError(f"unknown preset {preset!r}")
                old = self.overrides[subject_id]
                if preset == old:
                    return
                name = lambda key: "Use unit default" if key is None else self.labels[key]
                change = f"{self.bed_name(subject_id)}: {name(old)} \u2192 {name(preset)}"
                self.overrides[subject_id] = preset
            self.settings_log.append({"at": time.time(), "replay_s": self.replay_s, "change": change})
            for sid, bed in self.beds.items():
                bed.set_preset(self.overrides[sid] or self.unit_default)

    def bed_name(self, subject_id: int) -> str:
        return f"Bed {self.bed_numbers[subject_id]} (EEG record {subject_id})"

    def feedback(self, subject_id: int, alarm_id: int, verdict: str | None) -> None:
        """Record a nurse's verdict on an alarm (None clears it). Display and log only; it never changes detection."""
        if verdict is not None and verdict not in VERDICTS:
            raise ValueError(f"unknown verdict {verdict!r}")
        with self.lock:
            alarm = self.beds[subject_id].alarms[alarm_id]
            alarm["feedback"] = verdict
            entry = {"at": time.time(), "subject_id": subject_id, "alarm_id": alarm_id, "start_s": alarm["start_s"],
                     "end_s": alarm["end_s"], "preset": alarm["preset"], "verdict": verdict}
        FEEDBACK_LOG.parent.mkdir(exist_ok=True)
        with FEEDBACK_LOG.open("a") as log:
            log.write(json.dumps(entry) + "\n")

    def monitored_s(self, bed: Bed) -> float:
        return min(self.replay_s, bed.duration_s)

    def eeg_segment(self, bed: Bed, from_s: float, to_s: float, channels=None) -> dict | None:
        """EEG between from_s and to_s, never past the current replay time."""
        eeg = self.eeg[bed.subject_id]
        if eeg is None:
            return None
        start = max(0, int(from_s * DISPLAY_FS))
        stop = max(start, int(min(to_s, self.replay_s) * DISPLAY_FS))
        rows = eeg[channels, start:stop] if channels is not None else eeg[:, start:stop]
        return {"start_s": start / DISPLAY_FS, "fs": DISPLAY_FS, "data": [as_json_list(row) for row in rows]}

    def bed_state(self, bed: Bed) -> dict:
        return {"subject_id": bed.subject_id, "bed_number": self.bed_numbers[bed.subject_id],
                "status": "ended" if bed.completed else "monitoring", "fold": bed.fold,
                "signal": bed.signal(), "above_threshold": bed.above_threshold(),
                "monitored_s": self.monitored_s(bed), "duration_s": bed.duration_s, "threshold": bed.threshold,
                "preset": bed.preset, "override": self.overrides[bed.subject_id],
                "alarms": [dict(alarm) for alarm in bed.alarms]}

    def summary(self) -> dict:
        with self.lock:
            beds = []
            for bed in self.beds.values():
                monitored_s = self.monitored_s(bed)
                beds.append({
                    **self.bed_state(bed),
                    "scores": [list(score) for score in bed.scores if score[0] > monitored_s - SCORE_WINDOW_S],
                    "trace": self.eeg_segment(bed, monitored_s - CARD_EEG_S, monitored_s, CARD_CHANNELS),
                })
            return {"speed": self.speed, "replay_s": self.replay_s, "card_channels": [CHANNELS[i] for i in CARD_CHANNELS],
                    "card_eeg_s": CARD_EEG_S, "score_window_s": SCORE_WINDOW_S, "shift_h": SHIFT_H,
                    "presets": self.presets, "unit_default": self.unit_default,
                    "settings_log": list(self.settings_log), "beds": beds}

    def patient(self, subject_id: int, eeg_from_s: float, eeg_to_s: float) -> dict:
        with self.lock:
            bed = self.beds[subject_id]
            state = self.bed_state(bed)
            for alarm in state["alarms"]:
                alarm["channels"] = [CHANNELS[i] for i, _ in bed.driving_channels(alarm)]
            return {
                **state, "postprocessing": bed.config.name, "channels": CHANNELS,
                "scores": [list(score) for score in bed.scores], "eeg": self.eeg_segment(bed, eeg_from_s, eeg_to_s),
            }


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, station: Station, **kwargs):
        self.station = station
        super().__init__(*args, directory=str(STATIC_DIR), **kwargs)

    def do_GET(self) -> None:
        url = urlparse(self.path)
        if url.path == "/api/state":
            self.send_json(self.station.summary())
        elif url.path.startswith("/api/patient/"):
            try:
                subject_id = int(url.path.rsplit("/", 1)[1])
                query = parse_qs(url.query)
                eeg_from_s, eeg_to_s = float(query["eeg_from"][0]), float(query["eeg_to"][0])
            except (ValueError, KeyError) as error:
                self.send_json({"error": f"bad request: {error}"}, HTTPStatus.BAD_REQUEST)
                return
            if subject_id not in self.station.beds:
                self.send_json({"error": f"unknown patient {subject_id}"}, HTTPStatus.NOT_FOUND)
                return
            self.send_json(self.station.patient(subject_id, eeg_from_s, eeg_to_s))
        else:
            super().do_GET()

    def do_POST(self) -> None:
        if self.path not in ("/api/acknowledge", "/api/settings", "/api/feedback"):
            self.send_json({"error": "not found"}, HTTPStatus.NOT_FOUND)
            return
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or "{}")
            if self.path == "/api/acknowledge":
                self.station.acknowledge(int(body["subject_id"]), int(body["alarm_id"]))
            elif self.path == "/api/feedback":
                self.station.feedback(int(body["subject_id"]), int(body["alarm_id"]), body.get("verdict"))
            else:
                subject_id = body.get("subject_id")
                self.station.set_preset(None if subject_id is None else int(subject_id), body.get("preset"))
        except (ValueError, KeyError, IndexError, TypeError) as error:
            self.send_json({"error": str(error)}, HTTPStatus.BAD_REQUEST)
            return
        self.send_json({"ok": True})

    def send_json(self, payload: dict, status: HTTPStatus = HTTPStatus.OK) -> None:
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format, *args) -> None:
        pass    # the page polls every second; request logs would drown everything else


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--patients", type=int, nargs="+", default=DEMO_PATIENTS)
    parser.add_argument("--raw-dir", type=Path, default=RAW_DIR, help="directory holding eeg<id>.edf")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--speed", type=float, default=1.0, help="replay speed; above 1 for demonstrations only")
    args = parser.parse_args()
    if args.speed <= 0:
        parser.error("--speed must be positive")

    beds = load_beds(args.patients)
    eeg = {}
    for subject_id in args.patients:
        eeg[subject_id] = load_display_eeg(args.raw_dir / f"eeg{subject_id}.edf")
        print(f"patient {subject_id}: {'EEG loaded' if eeg[subject_id] is not None else 'EEG not available locally'}")

    station = Station(beds, eeg, args.speed)
    for preset in station.presets:
        missing = [name for name in FIGURES if preset[name] is None]
        if missing:
            print(f"WARNING: {preset['label']}: {', '.join(missing)} not in operating_points.csv; "
                  f"the page shows 'not yet computed'")
    threading.Thread(target=station.run, daemon=True).start()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), partial(Handler, station=station))
    print(f"Monitoring station at http://localhost:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
