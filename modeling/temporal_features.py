"""Causal temporal features for the per-channel C1 model, built only from the saved per-channel feature matrices.

Each 12 s window t covers [6t, 6t + 12) s and is decided when it ends. For one channel and one base feature with
transformed value f(t):

  B   baseline deviation      f(t) - median{f(s) : s from t-60 to t-11}, needing at least 10 usable pool windows
  D2  previous non-overlapping window     f(t) - f(t-2)
  T4  short-term trend        (f(t) - f(t-4)) / 2, the least-squares slope over t, t-2, t-4; needs all three windows

Windows t-1 to t-10 are never in the baseline pool (the 60 s guard). Lag-1 windows share 6 s with window t, so lag 2
is the nearest window with no shared data.

A window is usable for a channel when it is eligible, the channel is valid there, and it is not an edge window. An
edge window is t = 0 or a window whose predecessor is ineligible or absent: this is decided from the past alone and
may carry a filter transient. Unusable windows get NaN, are never a reference, and are never filled or interpolated.
A recording's windows are placed on their window_index grid, so a window that is absent behaves like a gap.

Nothing here takes labels, annotations, scores or any later window, and nothing is fitted: the log transform has no
fitted constant, and imputation and scaling stay inside the training-fold pipeline of modeling.models. Upstream
preprocessing is not covered by this module: the zero-phase filters can look about 0.75-1.75 s past a window's end
(METHODOLOGY.md section 21.2), and channel validity uses whole-recording QC.
"""

from __future__ import annotations

import hashlib
import json

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from helsinki.features import FEATURE_SETS
from helsinki.spike_features import SPIKE_FEATURES

HORIZON_WINDOWS = 60                # the oldest pool window is t-60
GUARD_WINDOWS = 10                  # windows t-1 to t-10 are never in the pool
POOL_WINDOWS = HORIZON_WINDOWS - GUARD_WINDOWS
MIN_BASELINE_WINDOWS = 10
LAG_DIFFERENCE = 2
LAG_TREND = 4
CHUNK_WINDOWS = 256                 # baseline windows sorted at once; bounds memory on long recordings

C1_FEATURE_NAMES = tuple(name for name, *_ in FEATURE_SETS["secondary"]) + tuple(SPIKE_FEATURES)
N_C1_FEATURES = len(C1_FEATURE_NAMES)   # 68

# Chosen before any temporal result, from physiology and label-free structure (lag autocorrelation, skew, redundancy).
BASE_FEATURES = ("line_length", "rms_amp", "snleo_mean", "spectral_entropy", "sef90", "hjorth_mobility", "svd_entropy",
                 "band_0_2_norm", "acf_peak", "spectral_peak_prominence", "spike_count", "spike_corr_mean")
LOG_FEATURES = ("line_length", "rms_amp", "snleo_mean")
BASE_INDICES = tuple(C1_FEATURE_NAMES.index(name) for name in BASE_FEATURES)
N_BASE = len(BASE_FEATURES)

BLOCKS = ("B", "D2", "T4")
N_TEMPORAL = len(BLOCKS) * N_BASE   # 36
MODELS = {"T-BD": ("B", "D2", "T4"), "T-B": ("B",), "T-D": ("D2", "T4")}

_LOG_COLUMNS = np.array([name in LOG_FEATURES for name in BASE_FEATURES])
FROZEN_SPEC_SHA256 = "1c61971d47f30cc8df801aa9e28220713ac08a119233eac63cd1cee0f2b10f33"


def feature_spec() -> dict:
    """Every choice that defines the temporal features."""
    return {"c1_features": list(C1_FEATURE_NAMES), "base_features": list(BASE_FEATURES), "log_features": list(LOG_FEATURES),
            "horizon_windows": HORIZON_WINDOWS, "guard_windows": GUARD_WINDOWS, "min_baseline_windows": MIN_BASELINE_WINDOWS,
            "lag_difference": LAG_DIFFERENCE, "lag_trend": LAG_TREND, "blocks": list(BLOCKS), "models": {k: list(v) for k, v in MODELS.items()},
            "edge_rule": "t == 0 or window t-1 ineligible or absent"}


def spec_sha256() -> str:
    return hashlib.sha256(json.dumps(feature_spec(), sort_keys=True).encode()).hexdigest()


def temporal_column_names() -> list[str]:
    return [f"{block}_{name}" for block in BLOCKS for name in BASE_FEATURES]


def block_columns(model: str) -> np.ndarray:
    """Positions in the 36-column temporal block used by `model`; "C1" uses none."""
    blocks = () if model == "C1" else MODELS[model]
    return np.array([BLOCKS.index(b) * N_BASE + i for b in blocks for i in range(N_BASE)], int)


def n_model_features(model: str) -> int:
    return N_C1_FEATURES + len(block_columns(model))


def base_values(c1_features: np.ndarray) -> np.ndarray:
    """(n_windows, n_channels, 12) untransformed base features from the (n_windows, n_channels, 68) C1 matrix."""
    return np.asarray(c1_features[:, :, list(BASE_INDICES)])


def transform(base: np.ndarray) -> np.ndarray:
    """float64 copy with the energy-like columns logged; a non-positive value there becomes NaN, never inf."""
    out = np.array(base, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        out[..., _LOG_COLUMNS] = np.log(out[..., _LOG_COLUMNS])
    out[~np.isfinite(out)] = np.nan
    return out


def trailing_median(f: np.ndarray) -> np.ndarray:
    """Per row t of `f` (NaN = unusable), the median of usable rows t-60 to t-11; NaN with too few of them."""
    out = np.full(f.shape, np.nan)
    n = len(f)
    if n <= GUARD_WINDOWS + 1:
        return out
    pool = np.concatenate([np.full((POOL_WINDOWS - 1, *f.shape[1:]), np.nan), f[:n - GUARD_WINDOWS - 1]])
    n_rows = len(pool) - POOL_WINDOWS + 1            # row r of the pool's windows is t = r + GUARD_WINDOWS + 1
    for start in range(0, n_rows, CHUNK_WINDOWS):
        stop = min(start + CHUNK_WINDOWS, n_rows)
        window = sliding_window_view(pool[start:stop + POOL_WINDOWS - 1], POOL_WINDOWS, axis=0)
        count = (~np.isnan(window)).sum(axis=-1)
        ordered = np.sort(window, axis=-1)           # NaN sorts last
        low = np.take_along_axis(ordered, np.maximum(count - 1, 0)[..., None] // 2, axis=-1)[..., 0]
        high = np.take_along_axis(ordered, np.minimum(count // 2, POOL_WINDOWS - 1)[..., None], axis=-1)[..., 0]
        out[start + GUARD_WINDOWS + 1:stop + GUARD_WINDOWS + 1] = np.where(count >= MIN_BASELINE_WINDOWS, (low + high) / 2, np.nan)
    return out


def patient_block(base: np.ndarray, window_index: np.ndarray, eligible: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """(n_rows, n_channels, 36) float32 temporal features of one patient's rows, in the rows' own order."""
    window_index = np.asarray(window_index, int)
    if len(np.unique(window_index)) != len(window_index) or (window_index < 0).any():
        raise ValueError("window_index must be unique and non-negative within a patient")
    if base.shape[-1] != N_BASE:
        raise ValueError(f"expected {N_BASE} base features, got {base.shape[-1]}")
    n_rows, n_channels = base.shape[:2]
    out = np.full((n_rows, n_channels, N_TEMPORAL), np.nan, np.float32)
    if n_rows == 0:
        return out

    n_grid = int(window_index.max()) + 1
    f = np.full((n_grid, n_channels, N_BASE), np.nan)
    f[window_index] = transform(base)
    eligible_grid = np.zeros(n_grid, bool)
    eligible_grid[window_index] = np.asarray(eligible, bool)
    valid_grid = np.zeros((n_grid, n_channels), bool)
    valid_grid[window_index] = np.asarray(valid, bool)

    edge = np.r_[True, ~eligible_grid[:-1]]
    usable = (eligible_grid & ~edge)[:, None] & valid_grid
    f[~usable] = np.nan

    baseline = f - trailing_median(f)
    difference = np.full(f.shape, np.nan)
    difference[LAG_DIFFERENCE:] = f[LAG_DIFFERENCE:] - f[:-LAG_DIFFERENCE]
    trend = np.full(f.shape, np.nan)
    trend[LAG_TREND:] = (f[LAG_TREND:] - f[:-LAG_TREND]) / 2
    trend[LAG_TREND:][np.isnan(f[LAG_DIFFERENCE:-LAG_DIFFERENCE])] = np.nan

    block = np.concatenate([baseline, difference, trend], axis=2)
    out[:] = block[window_index]
    return out


def temporal_features(base: np.ndarray, subject_id: np.ndarray, window_index: np.ndarray, eligible: np.ndarray,
                      valid: np.ndarray) -> np.ndarray:
    """(n_windows, n_channels, 36) float32 temporal features; every patient is computed on its own."""
    subject_id = np.asarray(subject_id)
    window_index, eligible, valid = np.asarray(window_index), np.asarray(eligible, bool), np.asarray(valid, bool)
    if not len(base) == len(subject_id) == len(window_index) == len(eligible) == len(valid):
        raise ValueError("inputs are not row-aligned")
    out = np.full((*base.shape[:2], N_TEMPORAL), np.nan, np.float32)
    for subject in np.unique(subject_id):
        rows = np.flatnonzero(subject_id == subject)
        out[rows] = patient_block(np.asarray(base[rows]), window_index[rows], eligible[rows], valid[rows])
    return out


def assemble(c1_features: np.ndarray, temporal: np.ndarray, model: str) -> np.ndarray:
    """(n_windows, n_channels, n_model_features) input of one model: the C1 columns first, unchanged."""
    columns = block_columns(model)
    if len(columns) == 0:
        return c1_features
    return np.concatenate([np.asarray(c1_features), temporal[:, :, columns]], axis=2)
