"""Check that the live replay reproduces the saved T-BD alarms (majority reference, 1 FA/h).

    .venv/bin/python -m monitor.verify              # demo patients
    .venv/bin/python -m monitor.verify 16 64

The saved alarms are used only here, never to trigger notifications.
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from modeling.common import RESULTS_DIR
from monitor.bed import DEMO_PATIENTS, LOOKAHEAD_S, load_beds

SAVED_ALARMS = RESULTS_DIR / "final_evaluation" / "data" / "alarms__T-BD__majority__1.parquet"


def main() -> None:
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
