import itertools

import numpy as np
import pandas as pd

from modeling.events import COUNT_COLUMNS, PostProcessing
from modeling.light_smoothing import criteria, select


def fold_curves():
    """Two folds, two thresholds; smoothing 1 detects more than smoothing 3 at the same false alarms."""
    rows = []
    for fold, smooth, thr in itertools.product((0, 1), (1, 3), (0.5, 0.9)):
        row = dict.fromkeys(COUNT_COLUMNS, 0)
        row.update(fold=fold, smooth=smooth, min_duration_s=0, merge_gap_s=0, threshold=thr, hours=10, n_events=10,
                   n_detected=(8 if smooth == 1 else 6) if thr == 0.9 else 9, n_false_alarms=5 if thr == 0.9 else 50)
        rows.append(row)
    return pd.DataFrame(rows)


def test_select_keeps_to_the_restricted_grid():
    full = select(fold_curves(), [PostProcessing(1, 0, 0), PostProcessing(3, 0, 0)], 1.0)
    s3 = select(fold_curves(), [PostProcessing(3, 0, 0)], 1.0)
    assert {c.smooth for c, _ in full.values()} == {1}
    assert {c.smooth for c, _ in s3.values()} == {3}
    assert all(t == 0.9 for _, t in s3.values())


def test_criteria_pass_and_fail_individually():
    m = {"fa_target": 1.0, "d_timely_short": 0.06, "d_timely_short_ci_low": 0.01, "d_sensitivity": -0.01,
         "d_sensitivity_ci_low": -0.04, "fa_per_h": 1.08, "patients_fa_gt1": 22, "patients_fa_gt1_ref": 19,
         "d_timely_short_without 16": 0.02, "d_timely_short_without 41": 0.03, "d_timely_short_without 16 and 41": 0.01,
         "folds_not_behind": 4, "top_patient_share": 0.3, "d_timely_short_ci_low_adj": -0.01,
         "d_sensitivity_ci_low_adj": -0.06}
    c = criteria(m)
    assert c["supported"] and not c["P1_adjusted"] and not c["G1_adjusted"] and not c["supported_adjusted"]
    c = criteria({**m, "d_sensitivity": -0.021, "fa_per_h": 1.11, "folds_not_behind": 3})
    assert not c["supported"] and not c["G1"] and not c["G2"] and not c["R2"]
    assert c["P1"] and c["G3"] and c["R1"] and c["R3"]
    assert not criteria({**m, "top_patient_share": np.nan})["R3"]
