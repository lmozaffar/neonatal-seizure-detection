"""Check that the live replay reproduces the saved T-BD-S3 detections.

    .venv/bin/python -m monitor.verify              # demo patients, Balanced, against the saved 1 FA/h alarms
    .venv/bin/python -m monitor.verify 16 64
    .venv/bin/python -m monitor.verify --presets    # every preset, all 79 patients, against operating_points.csv

--presets replays every patient to the end at each preset and checks that (1) the live alarms equal the
detections of the offline evaluation (modeling.final_evaluation.operating_point) at that preset's saved selection,
and (2) the counts of those detections against the 2-of-3 expert reference (detected seizures, false alarms,
FA/h) equal the preset's row of results/tbd_s3_profile/operating_points.csv.

The saved alarms and annotations are used only here, never to trigger notifications.
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from modeling.common import RESULTS_DIR
from monitor.bed import DEMO_PATIENTS, LOOKAHEAD_S, MODEL, OPERATING_POINTS, PREDICTIONS, PRESETS, load_beds, load_selection

SAVED_ALARMS = RESULTS_DIR / "tbd_s3_profile" / "alarms_T-BD-S3_majority_1.parquet"


def replay(subject_id: int, preset: str) -> list[tuple[int, int, int, float, bool]]:
    bed = load_beds([subject_id], preset)[subject_id]
    bed.advance(np.inf)
    return [(subject_id, alarm["start_s"], alarm["end_s"], alarm["evidence_s"],
             alarm["notified_s"] == alarm["evidence_s"] + LOOKAHEAD_S) for alarm in bed.alarms]


def verify_presets() -> bool:
    from joblib import Parallel, delayed

    from modeling.events import load_all_annotations
    from modeling.final_evaluation import op_row, operating_point
    from modeling.protocols import MAJORITY

    pred = pd.read_parquet(PREDICTIONS)
    subjects = np.sort(pred.subject_id.unique())
    annotations = load_all_annotations(subjects)
    saved = pd.read_csv(OPERATING_POINTS)
    all_ok = True
    for key, label, target in PRESETS:
        op = operating_point(pred, annotations, MAJORITY, load_selection(target), subjects)
        row = op_row({"model": MODEL, "protocol": MAJORITY.name, "fa_target": target}, op, subjects)
        file = saved[(saved.model == MODEL) & (saved.protocol == MAJORITY.name) & np.isclose(saved.fa_target, target)]
        file = file.iloc[0]

        offline = op["alarms"].sort_values(["subject_id", "start_s"])
        offline = [(int(a), int(b), int(c), float(d)) for a, b, c, d in
                   zip(offline.subject_id, offline.start_s, offline.end_s, offline.alarm_s)]
        live = sorted(x for part in Parallel(n_jobs=-2)(delayed(replay)(int(s), key) for s in subjects) for x in part)
        on_time = all(x[4] for x in live)
        same_alarms = [x[:4] for x in live] == offline

        counts = {c: (row[c], file[c]) for c in ("n_events", "n_detected", "n_false_alarms", "fa_per_h", "sensitivity")}
        same_counts = all(np.isclose(a, b, rtol=1e-12, atol=0) for a, b in counts.values())
        ok = same_alarms and on_time and same_counts
        all_ok &= ok
        print(f"{label} (target {target:g} FA/h): {len(live)} live alarms over {len(subjects)} patients, "
              f"{len(offline)} offline detections, {'match' if same_alarms else 'MISMATCH'}, "
              f"{'on time' if on_time else 'LATE NOTIFICATION'}")
        print(f"    detected {int(row['n_detected'])}/{int(row['n_events'])} (file {int(file.n_detected)}/{int(file.n_events)}), "
              f"false alarms {int(row['n_false_alarms'])} (file {int(file.n_false_alarms)}), "
              f"FA/h {row['fa_per_h']:.4f} (file {file.fa_per_h:.4f}), "
              f"sensitivity {row['sensitivity']:.4f} (file {file.sensitivity:.4f}): "
              f"{'counts match' if same_counts else 'COUNTS DIFFER'}", flush=True)
    return all_ok


def main() -> None:
    if sys.argv[1:] == ["--presets"]:
        sys.exit(0 if verify_presets() else 1)
    subject_ids = [int(arg) for arg in sys.argv[1:]] or DEMO_PATIENTS
    saved = pd.read_parquet(SAVED_ALARMS).sort_values(["subject_id", "start_s"])
    all_ok = True
    for subject_id, bed in load_beds(subject_ids).items():
        bed.advance(np.inf)
        live = [(alarm["start_s"], alarm["end_s"], alarm["evidence_s"]) for alarm in bed.alarms]
        expected = saved[saved.subject_id == subject_id]
        expected = [(int(s), int(e), float(a)) for s, e, a in zip(expected.start_s, expected.end_s, expected.alarm_s)]
        on_time = all(alarm["notified_s"] == alarm["evidence_s"] + LOOKAHEAD_S for alarm in bed.alarms)
        ok = live == expected and on_time
        all_ok &= ok
        print(f"patient {subject_id}: {len(live)} live alarms, {len(expected)} saved, "
              f"{'match' if live == expected else 'MISMATCH'}, {'on time' if on_time else 'LATE NOTIFICATION'}")
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
