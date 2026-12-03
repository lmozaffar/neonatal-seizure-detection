"""Synthetic-data tests of modeling.temporal_features. No real EEG, features or annotations are read."""

import ast
import inspect
from pathlib import Path

import numpy as np
import pytest

import modeling.temporal_features as tf

N_CH = 2
B_COL = {name: i for i, name in enumerate(tf.BASE_FEATURES)}
SEF = B_COL["sef90"]            # an untransformed base feature
LL = B_COL["line_length"]       # a logged base feature
OFFSET = {"B": 0, "D2": tf.N_BASE, "T4": 2 * tf.N_BASE}


def series(values, channels=N_CH):
    """(n, channels, 12) with `values` in every base column; values must be positive so logging is defined."""
    values = np.asarray(values, float)
    return np.broadcast_to(values[:, None, None], (len(values), channels, tf.N_BASE)).copy()


def compute(base, eligible=None, valid=None, window_index=None):
    n = len(base)
    window_index = np.arange(n) if window_index is None else np.asarray(window_index)
    eligible = np.ones(n, bool) if eligible is None else np.asarray(eligible, bool)
    valid = np.ones(base.shape[:2], bool) if valid is None else np.asarray(valid, bool)
    return tf.patient_block(base, window_index, eligible, valid)


def column(block, name, feature=SEF, channel=0):
    return block[:, channel, OFFSET[name] + feature]


def random_base(n, seed=0, channels=N_CH):
    return np.random.default_rng(seed).lognormal(0, 1, (n, channels, tf.N_BASE))


def assert_same(a, b):
    assert np.array_equal(a, b, equal_nan=True)


# ---- definition ----------------------------------------------------------------------

def test_counts_and_column_order():
    assert (tf.N_C1_FEATURES, tf.N_BASE, tf.N_TEMPORAL) == (68, 12, 36)
    assert (tf.n_model_features("C1"), tf.n_model_features("T-B"), tf.n_model_features("T-D"), tf.n_model_features("T-BD")) == (68, 80, 92, 104)
    assert tf.temporal_column_names()[0] == "B_line_length"
    assert tf.temporal_column_names()[12] == "D2_line_length"
    assert tf.temporal_column_names()[24] == "T4_line_length"
    assert len(set(tf.temporal_column_names())) == 36


def test_frozen_specification():
    assert tf.spec_sha256() == tf.FROZEN_SPEC_SHA256


def test_block_columns_match_blocks():
    assert tf.block_columns("C1").size == 0
    assert list(tf.block_columns("T-B")) == list(range(12))
    assert list(tf.block_columns("T-D")) == list(range(12, 36))
    assert list(tf.block_columns("T-BD")) == list(range(36))


def test_base_indices_point_at_the_named_features():
    c1 = np.arange(tf.N_C1_FEATURES, dtype=float)[None, None, :]
    assert list(tf.base_values(c1).ravel()) == list(tf.BASE_INDICES)
    assert tf.C1_FEATURE_NAMES[tf.BASE_INDICES[0]] == "line_length"
    assert tf.C1_FEATURE_NAMES[58:] == ("snleo_skew", "snleo_regularity", "spike_count", "spike_width_ms", "spike_gap_ms", "spike_corr_mean",
                                        "spike_corr_std", "snleo_mean", "snleo_std", "spikiness")


def test_transform_logs_only_energy_features():
    out = tf.transform(np.full((1, 1, tf.N_BASE), np.e))
    for name, i in B_COL.items():
        assert out[0, 0, i] == pytest.approx(1.0 if name in tf.LOG_FEATURES else np.e)


def test_non_positive_values_become_nan_not_infinite():
    base = np.ones((1, 1, tf.N_BASE))
    base[0, 0, LL] = 0.0
    out = tf.transform(base)
    assert np.isnan(out[0, 0, LL])
    assert not np.isinf(out).any()


def test_assemble_keeps_c1_columns_first_and_unchanged():
    c1 = np.random.default_rng(0).random((3, 2, 68), dtype=np.float32)
    temporal = np.random.default_rng(1).random((3, 2, 36), dtype=np.float32)
    x = tf.assemble(c1, temporal, "T-D")
    assert x.shape == (3, 2, 92)
    assert_same(x[:, :, :68], c1)
    assert_same(x[:, :, 68:], temporal[:, :, 12:])


def test_assemble_of_the_baseline_is_exactly_c1():
    c1 = np.zeros((2, 2, 68), np.float32)
    assert tf.assemble(c1, None, "C1") is c1


# ---- difference and trend ------------------------------------------------------------

def test_difference_reads_the_window_two_back():
    b = compute(series(np.arange(1.0, 13.0) ** 2))
    d = column(b, "D2")
    assert d[5] == pytest.approx(36 - 16)
    assert d[8] == pytest.approx(81 - 49)


def test_trend_is_the_least_squares_slope_of_three_windows():
    values = np.array([3.0, 9.0, 4.0, 11.0, 2.0, 7.0, 5.0, 8.0, 6.0, 12.0])
    t = column(compute(series(values)), "T4")
    for i in (6, 8, 9):                # windows whose t-4, t-2 and t are all usable
        y = values[[i - 4, i - 2, i]]
        assert t[i] == pytest.approx(np.polyfit([0, 1, 2], y, 1)[0])


def test_early_windows_have_no_short_term_features():
    b = compute(series(np.arange(1.0, 13.0)))
    # window 0 is an edge window, so it can never be a reference
    assert np.isnan(column(b, "D2")[:3]).all()
    assert np.isfinite(column(b, "D2")[3])
    assert np.isnan(column(b, "T4")[:5]).all()
    assert np.isfinite(column(b, "T4")[5])


def test_a_logged_feature_differences_on_the_log_scale():
    b = compute(series(np.exp(np.arange(0.0, 12.0))))
    assert column(b, "D2", feature=LL)[6] == pytest.approx(2.0)


# ---- baseline ------------------------------------------------------------------------

def brute_force(f, t):
    pool = f[max(0, t - 60):max(0, t - 10)]
    pool = pool[np.isfinite(pool)]
    return np.nan if len(pool) < 10 else f[t] - np.median(pool)


def test_baseline_matches_a_brute_force_median():
    values = np.random.default_rng(3).lognormal(0, 1, 200)
    expected_pool = values.copy()
    expected_pool[0] = np.nan           # window 0 is an edge window and never enters a pool
    b = column(compute(series(values)), "B")
    for t in range(1, 200):
        expected = brute_force(expected_pool, t)
        if np.isnan(expected):
            assert np.isnan(b[t])
        else:
            assert b[t] == pytest.approx(expected, abs=1e-5)


def test_baseline_median_of_an_even_pool_is_the_midpoint():
    values = np.ones(90)
    values[1:51] = np.arange(1.0, 51.0)      # 50 pool windows for t = 61: windows 1 to 50
    values[61] = 100.0
    b = column(compute(series(values)), "B")
    assert b[61] == pytest.approx(100.0 - 25.5, abs=1e-4)


def test_guard_windows_never_enter_the_baseline():
    values = np.ones(80)
    a = column(compute(series(values)), "B")
    changed = values.copy()
    changed[60:70] = 1e6                     # t-10 to t-1 of window 70
    b = column(compute(series(changed)), "B")
    assert b[70] == pytest.approx(a[70] + 0)  # window 70 is itself unchanged and its pool is unchanged


def test_the_window_just_outside_the_guard_is_in_the_pool():
    values = np.ones(40)
    values[10:30] = 5.0                       # window 29 is t-11 of window 40 when it exists
    extended = np.r_[values, [1.0]]
    b = column(compute(series(extended)), "B")
    assert b[40] == pytest.approx(1.0 - 5.0)


def test_horizon_excludes_windows_older_than_sixty_back():
    values = np.ones(90)
    values[1:20] = 1000.0                     # older than t-60 for t = 85 (pool is windows 25 to 74)
    b = column(compute(series(values)), "B")
    assert b[85] == pytest.approx(0.0, abs=1e-5)


def test_first_baseline_needs_ten_usable_windows():
    b = column(compute(series(np.arange(1.0, 40.0))), "B")
    assert np.isnan(b[:21]).all()
    assert np.isfinite(b[21])


def test_short_recordings_have_no_baseline():
    assert np.isnan(column(compute(series(np.ones(11))), "B")).all()
    assert np.isnan(column(compute(series(np.ones(5))), "B")).all()


def test_median_resists_a_minority_of_outliers():
    values = np.ones(90)
    values[30:45] = 1e4                       # 15 of 50 pool windows for t = 80
    assert column(compute(series(values)), "B")[80] == pytest.approx(0.0, abs=1e-5)


def test_baseline_computation_does_not_depend_on_chunking(monkeypatch):
    base = random_base(700, seed=9)
    whole = compute(base)
    monkeypatch.setattr(tf, "CHUNK_WINDOWS", 17)
    assert_same(compute(base), whole)


# ---- gaps, edges, invalid channels ---------------------------------------------------

def test_ineligible_windows_get_no_features_and_are_not_filled():
    eligible = np.ones(40, bool)
    eligible[20:23] = False
    b = compute(series(np.arange(1.0, 41.0)), eligible)
    assert np.isnan(b[20:23]).all()


def test_first_window_after_a_gap_is_an_edge_window():
    eligible = np.ones(40, bool)
    eligible[20] = False
    b = compute(series(np.arange(1.0, 41.0)), eligible)
    assert np.isnan(b[21]).all()
    assert np.isfinite(column(b, "D2")[24])     # windows 22 and 24 are usable


def test_an_edge_window_is_never_a_reference():
    eligible = np.ones(40, bool)
    eligible[20] = False
    b = compute(series(np.arange(1.0, 41.0)), eligible)
    assert np.isnan(column(b, "D2")[23])        # window 21 is an edge window
    assert np.isnan(column(b, "D2")[22])        # window 20 is ineligible
    assert np.isnan(column(b, "T4")[25])        # window 21 again, at lag 4
    assert np.isnan(column(b, "T4")[24])        # window 22 is usable, but window 20 is not


def test_trend_needs_the_middle_window():
    valid = np.ones((30, N_CH), bool)
    valid[10, 0] = False
    b = compute(series(np.arange(1.0, 31.0)), valid=valid)
    assert np.isnan(column(b, "T4", channel=0)[12])
    assert np.isfinite(column(b, "T4", channel=1)[12])


def test_edge_and_gap_windows_stay_out_of_the_baseline():
    values = np.ones(90)
    eligible = np.ones(90, bool)
    eligible[40:42] = False                     # window 42 is then an edge window
    values[40:43] = 1e6
    b = column(compute(series(values), eligible), "B")
    assert b[70] == pytest.approx(0.0, abs=1e-5)


def test_invalid_channel_is_masked_only_on_that_channel():
    valid = np.ones((40, N_CH), bool)
    valid[20, 0] = False
    base = series(np.arange(1.0, 41.0))
    base[20, 0] = 1e6
    b = compute(base, valid=valid)
    assert np.isnan(b[20, 0]).all()
    assert np.isfinite(b[20, 1, OFFSET["D2"]:]).any()
    assert np.isnan(column(b, "D2", channel=0)[22])
    assert np.isfinite(column(b, "D2", channel=1)[22])


def test_finite_values_on_invalid_channels_are_ignored():
    """The real matrices hold 23 channel-windows that are marked invalid but carry finite values."""
    n = 90
    valid = np.ones((n, N_CH), bool)
    valid[40:44, 0] = False
    a, b = series(np.ones(n)), series(np.ones(n))
    b[40:44, 0] = 1e9
    assert_same(compute(a, valid=valid), compute(b, valid=valid))


def test_absent_windows_behave_like_a_gap():
    windows = np.r_[np.arange(0, 20), np.arange(22, 40)]
    b = tf.patient_block(series(np.arange(1.0, 39.0)), windows, np.ones(38, bool), np.ones((38, N_CH), bool))
    assert np.isnan(b[20]).all()               # window 22 follows the absent window 21
    assert np.isnan(column(b, "D2")[21])       # window 23 would read the absent window 21


def test_long_gap_empties_the_baseline_and_restarts_warm_up():
    n = 200
    eligible = np.ones(n, bool)
    eligible[40:115] = False                   # 75 windows, longer than the 60-window horizon
    b = column(compute(series(np.arange(1.0, n + 1.0)), eligible), "B")
    # after the gap: edge window 115, then pool windows 116..125 become available for t = 136
    assert np.isnan(b[115:136]).all()
    assert np.isfinite(b[136])


def test_short_gap_does_not_reset_the_baseline():
    eligible = np.ones(100, bool)
    eligible[50:52] = False
    b = column(compute(series(np.arange(1.0, 101.0)), eligible), "B")
    assert np.isfinite(b[53])


def test_rows_in_any_order_give_the_same_features():
    base = random_base(120, seed=2)
    eligible = np.ones(120, bool)
    eligible[50] = False
    order = np.random.default_rng(1).permutation(120)
    in_order = compute(base, eligible)
    shuffled = tf.patient_block(base[order], order, eligible[order], np.ones((120, N_CH), bool))
    assert_same(shuffled, in_order[order])


def test_duplicate_or_negative_window_index_is_refused():
    with pytest.raises(ValueError):
        tf.patient_block(random_base(3), np.array([0, 1, 1]), np.ones(3, bool), np.ones((3, N_CH), bool))
    with pytest.raises(ValueError):
        tf.patient_block(random_base(2), np.array([-1, 0]), np.ones(2, bool), np.ones((2, N_CH), bool))


def test_wrong_number_of_base_columns_is_refused():
    with pytest.raises(ValueError):
        tf.patient_block(np.ones((3, 2, 5)), np.arange(3), np.ones(3, bool), np.ones((3, 2), bool))


def test_misaligned_inputs_are_refused():
    with pytest.raises(ValueError):
        tf.temporal_features(random_base(4), np.ones(3), np.arange(4), np.ones(4, bool), np.ones((4, N_CH), bool))


def test_output_is_float32_and_every_row_is_covered():
    base = random_base(30)
    out = tf.temporal_features(base, np.r_[np.ones(15, int), np.full(15, 2)], np.r_[np.arange(15), np.arange(15)], np.ones(30, bool), np.ones((30, N_CH), bool))
    assert out.dtype == np.float32
    assert out.shape == (30, N_CH, 36)


# ---- causality -----------------------------------------------------------------------

@pytest.mark.parametrize("cut", [1, 5, 21, 60, 137, 299])
def test_future_values_cannot_change_past_features(cut):
    n = 300
    rng = np.random.default_rng(cut)
    base = random_base(n, seed=4)
    eligible, valid = rng.random(n) > 0.05, rng.random((n, N_CH)) > 0.02
    full = compute(base, eligible, valid)
    b, e, v = base.copy(), eligible.copy(), valid.copy()
    b[cut:] = rng.lognormal(3, 3, b[cut:].shape)
    e[cut:] = rng.random(n - cut) > 0.5
    v[cut:] = rng.random((n - cut, N_CH)) > 0.5
    assert_same(compute(b, e, v)[:cut], full[:cut])


@pytest.mark.parametrize("cut", [1, 7, 21, 61, 200])
def test_a_truncated_recording_gives_the_same_prefix(cut):
    n = 260
    rng = np.random.default_rng(cut + 100)
    base = random_base(n, seed=5)
    eligible, valid = rng.random(n) > 0.05, rng.random((n, N_CH)) > 0.02
    full = compute(base, eligible, valid)
    assert_same(compute(base[:cut], eligible[:cut], valid[:cut]), full[:cut])


def test_a_future_gap_cannot_change_earlier_features():
    n = 120
    base = random_base(n, seed=8)
    eligible = np.ones(n, bool)
    full = compute(base, eligible)
    later = eligible.copy()
    later[90:] = False
    assert_same(compute(base, later)[:90], full[:90])


def test_the_perturbation_check_has_power():
    """Changing a window that a feature reads must change the feature, so the checks above can fail."""
    n = 100
    base = random_base(n, seed=6)
    full = compute(base)
    changed = base.copy()
    changed[80] *= 3
    out = compute(changed)
    assert not np.array_equal(out[82, :, OFFSET["D2"]:OFFSET["T4"]], full[82, :, OFFSET["D2"]:OFFSET["T4"]], equal_nan=True)
    assert not np.array_equal(out[84, :, OFFSET["T4"]:], full[84, :, OFFSET["T4"]:], equal_nan=True)
    later = base.copy()
    later[60:70] *= 100
    b_out = compute(later)
    assert not np.array_equal(b_out[85, :, :OFFSET["D2"]], full[85, :, :OFFSET["D2"]], equal_nan=True)


def _two_patients():
    base = np.concatenate([random_base(80, seed=10), random_base(80, seed=11)])
    subject = np.r_[np.full(80, 1), np.full(80, 2)]
    window = np.r_[np.arange(80), np.arange(80)]
    return base, subject, window, np.ones(160, bool), np.ones((160, N_CH), bool)


def test_one_patient_never_changes_another():
    base, subject, window, eligible, valid = _two_patients()
    full = tf.temporal_features(base, subject, window, eligible, valid)
    alone = tf.temporal_features(base[80:], subject[80:], window[80:], eligible[80:], valid[80:])
    assert_same(full[80:], alone)
    changed = base.copy()
    changed[:80] *= 1000
    assert_same(tf.temporal_features(changed, subject, window, eligible, valid)[80:], full[80:])
    changed = base.copy()
    changed[80:] *= 1000
    assert_same(tf.temporal_features(changed, subject, window, eligible, valid)[:80], full[:80])


def test_patient_rows_need_not_be_adjacent():
    base, subject, window, eligible, valid = _two_patients()
    full = tf.temporal_features(base, subject, window, eligible, valid)
    order = np.random.default_rng(0).permutation(160)
    assert_same(tf.temporal_features(base[order], subject[order], window[order], eligible[order], valid[order]), full[order])


def test_no_function_accepts_labels_or_scores():
    forbidden = {"label", "labels", "y", "score", "scores", "annotation", "annotations", "consensus", "fold", "folds"}
    for name in ("transform", "trailing_median", "patient_block", "temporal_features", "assemble", "base_values"):
        assert not forbidden & set(inspect.signature(getattr(tf, name)).parameters)


def test_module_code_never_names_a_future_or_label_source():
    """Docstrings may discuss these; identifiers and attributes may not."""
    tree = ast.parse(Path(tf.__file__).read_text())
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            names.add(node.id)
        elif isinstance(node, ast.Attribute):
            names.add(node.attr)
        elif isinstance(node, ast.keyword) and node.arg:
            names.add(node.arg)
    assert not names & {"label", "labels", "consensus_s", "any_expert_s", "filter_edge", "bfill", "ffill", "backfill", "interpolate", "center", "rolling", "shift"}
    assert "read_parquet" not in names and "read_csv" not in names
