import numpy as np
import pandas as pd

from modeling import final_evaluation as fe


def _events(**cols):
    base = dict(detected=False, thr=1.0, q95=0.5, q99=0.8, max_smoothed=0.0, max_raw=0.0, n_s_above_q99=0,
                crossing_after_end=False, evaluable_s=20)
    base.update(cols)
    return pd.DataFrame([base])


def test_missed_categories_are_first_match_and_exclusive():
    cases = [
        (dict(detected=True, max_smoothed=2.0), "detected"),
        (dict(max_smoothed=1.2, max_raw=1.5, n_s_above_q99=20), "M1"),        # M1 wins over M2 and M3
        (dict(max_smoothed=0.9, max_raw=1.1, n_s_above_q99=20), "M2"),
        (dict(max_smoothed=0.9, max_raw=0.9, n_s_above_q99=12), "M3"),
        (dict(max_smoothed=0.9, max_raw=0.9, n_s_above_q99=11, crossing_after_end=True), "M4"),
        (dict(max_smoothed=0.6, max_raw=0.6), "M5"),
        (dict(max_smoothed=0.4, max_raw=0.4), "M6"),
        (dict(max_smoothed=0.9, max_raw=0.9, n_s_above_q99=5, evaluable_s=5), "M3"),   # short event: min(12, evaluable)
    ]
    for cols, expected in cases:
        assert fe.categorise(_events(**cols)).iloc[0].startswith(expected), (cols, expected)


def test_bootstrap_is_deterministic_and_brackets_point():
    num = pd.Series([1, 2, 0, 3, 1], dtype=float)
    den = pd.Series([2, 2, 1, 4, 3], dtype=float)
    fe.IDX = None
    a = fe.boot(num, den)
    fe.IDX = None
    b = fe.boot(num, den)
    assert a == b and a[1] <= a[0] <= a[2] and np.isclose(a[0], 7 / 12)


def test_roles_keep_tbd_primary():
    assert fe.ROLE["T-BD"].startswith("PRIMARY")
    assert fe.ROLE["T-B"] == "exploratory" and fe.ROLE["LGBM-TB"] == "exploratory"


def test_lookahead_bounds_and_no_oracle_low_fa():
    assert fe.LOOKAHEAD_S == (0.0, 0.75, 1.75)
    assert 0.25 not in fe.FA_TARGETS                 # 0.25 FA/h only on descriptive sweeps, never as a selection


def test_constraint_flag_uses_both_counts():
    assert fe.exceeds(1.9, 1.95) == "below 2 FA/h"
    assert "standard" in fe.exceeds(2.0, 1.5)
    assert "consolidation-free" in fe.exceeds(1.5, 2.1)


def _op(detected, timely, n_fa, durations=(20, 90, 30)):
    ev = pd.DataFrame({"event_row": range(len(detected)), "subject_id": [1, 1, 2], "duration_s": durations,
                       "detected": detected, "timely": timely, "latency_s": [30.0 if d else np.nan for d in detected]})
    pat = pd.DataFrame({"subject_id": [1, 2], "n_fa": n_fa, "n_fa_cf": n_fa, "hours": [1.0, 1.0],
                        "covered_available_s": [10.0, 0.0], "covered_annotated_s": [12.0, 0.0], "seizure_s": [110.0, 30.0]})
    return {"events": ev, "patients": pat}


def test_compare_ops_gross_net_and_efficiency():
    a = _op([True, False, False], [False, False, False], [1, 0])
    b = _op([False, True, True], [False, True, False], [2, 1])
    r = fe.compare_ops({}, a, b, np.array([1, 2]))
    assert r["gross_gained"] == 2 and r["lost"] == 1 and r["net_gained"] == 1
    assert r["gross_gained_short"] == 1 and r["lost_short"] == 1 and r["net_gained_short"] == 0
    assert r["added_false_alarms"] == 2 and r["net_detections_per_added_fa"] == 0.5 and r["timely_net_gained"] == 1
    c = fe.compare_ops({}, b, a, np.array([1, 2]))
    assert not c["fa_monotonic"] and np.isnan(c["net_detections_per_added_fa"])   # FA fell: efficiency undefined

