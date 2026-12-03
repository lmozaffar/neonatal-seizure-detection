"""Phase 2: train the spike-feature and per-channel SVC arms on the patient folds.

    .venv/bin/python -m modeling.phase2_features --check-a0     # stage 3: the reproduction gate
    .venv/bin/python -m modeling.phase2_features --arms A1 S C0 C1   # stage 4, only after the gate passed
    .venv/bin/python -m modeling.phase2_features --benchmark    # pilot: per-channel SVC timing

Arms (RBF SVC of modeling.models; same settings everywhere, nothing tuned):
  A0  aggregated, set 2 (174 columns): the existing SVC, reproduced on fold 0 only
  A1  aggregated, set 2 + spike block (204)
  S   aggregated, spike block only (30)
  C0  per channel, the 58 set-2 channel features
  C1  per channel, the 58 features + the 10 spike features

Per-channel rows are (window, channel) pairs of valid channels. Training labels:
  1  window label 1, and seizure_per_channel_Dec_2017.xlsx (Tapani et al.) marks the
     channel in a seizure overlapping the window
  0  window label 0, every valid channel
  excluded  unmarked channels of label-1 windows, and label-1 windows no spreadsheet
     row overlaps (mostly 2-of-3-only seizures)
A window's score is the maximum over its valid channels. Training uses at most
MAX_POSITIVE_ROWS positive rows and SVC_MAX_NEGATIVES negative rows (seed 0). The
imputer and scaler sit inside the pipeline, fitted on the training folds only, and
a held-out patient is never in training.

Reads --processed-dir (from scripts/build_phase2_features.py) and writes to --out-dir,
which must be inside results/phase2/:
  a0_check.json                     fold-0 scores vs results/predictions_SVC_set2.parquet
  predictions/predictions_<arm>_phase2.parquet   same columns as run_experiments.py
  predictions/channel_scores_<arm>.npy           C0, C1: (n_windows, 18) float32, NaN if not scored
  cv_auroc.csv, spike_feature_auroc.csv
"""

from __future__ import annotations

import argparse
import json
import time
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import roc_auc_score

from helsinki.paths import ANNOTATIONS_DIR, DATA_ROOT
from helsinki.preprocessing import BIPOLAR_NAMES
from helsinki.spike_features import SPIKE_COLUMNS
from modeling.common import FEATURE_SET_2, N_SPLITS, RESULTS_DIR, add_folds, training_mask
from modeling.models import RANDOM_STATE, get_models, predict_scores
from modeling.run_experiments import PREDICTION_COLUMNS, evaluate

CHANNEL_ANNOTATIONS = ANNOTATIONS_DIR / "seizure_per_channel_Dec_2017.xlsx"
PROCESSED_DIR = DATA_ROOT / "processed"
PILOT_DIR = DATA_ROOT / "processed_pilot"
OUT_DIR = RESULTS_DIR / "phase2"
COMMITTED_A0 = RESULTS_DIR / "predictions_SVC_set2.parquet"
FEATURE_SET_NAME = "phase2"

AGGREGATED = {"A1": FEATURE_SET_2 + SPIKE_COLUMNS, "S": SPIKE_COLUMNS}
PER_CHANNEL = {"C0": False, "C1": True}       # arm -> include the spike block
ARMS = [*AGGREGATED, *PER_CHANNEL]
MAX_POSITIVE_ROWS = 10_000
A0_TOLERANCE = 1e-6
BENCHMARK_PREDICT_ROWS = 240_000


# ---- channel annotations ------------------------------------------------------------

_XLSX = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}


def _xlsx_rows(path: Path) -> list[dict[str, str]]:
    """Rows of the first sheet as {column letter: text}."""
    with zipfile.ZipFile(path) as z:
        shared = ["".join(si.itertext()) for si in ET.fromstring(z.read("xl/sharedStrings.xml")).findall("m:si", _XLSX)]
        sheet = ET.fromstring(z.read("xl/worksheets/sheet1.xml"))
    rows = []
    for r in sheet.iter(f"{{{_XLSX['m']}}}row"):
        row = {}
        for c in r.findall("m:c", _XLSX):
            value = c.find("m:v", _XLSX)
            if value is not None:
                column = "".join(ch for ch in c.get("r") if ch.isalpha())
                row[column] = shared[int(value.text)] if c.get("t") == "s" else value.text
        rows.append(row)
    return rows


def load_channel_annotations(path: Path = CHANNEL_ANNOTATIONS) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(seizures, dropped): subject_id, start_s, stop_s and one 0/1 column per channel, BIPOLAR_NAMES order.

    Rows with stop <= start or with no channel marked are data errors; they are returned in `dropped`."""
    rows = _xlsx_rows(path)
    header = rows[0]
    channels = [c for c, name in header.items() if name in BIPOLAR_NAMES]
    if tuple(header[c] for c in channels) != BIPOLAR_NAMES:
        raise ValueError(f"unexpected channel columns in {path}")
    table = pd.DataFrame([{"subject_id": int(r["A"]), "start_s": float(r["B"]), "stop_s": float(r["C"]),
                           **{header[c]: int(r.get(c, 0)) for c in channels}} for r in rows[1:] if r.get("A")])
    bad = (table.stop_s <= table.start_s) | (table[list(BIPOLAR_NAMES)].sum(axis=1) == 0)
    return table[~bad].reset_index(drop=True), table[bad].reset_index(drop=True)


def channel_labels(table: pd.DataFrame, seizures: pd.DataFrame) -> np.ndarray:
    """(n_windows, 18) int8: 1 positive, 0 negative, -1 excluded from per-channel training.

    `table` needs subject_id, start_s, end_s and label, one row per window."""
    labels = np.full((len(table), len(BIPOLAR_NAMES)), -1, np.int8)
    labels[table.label.to_numpy() == 0] = 0
    positives = table.label.to_numpy() == 1
    sid, start, end = table.subject_id.to_numpy(), table.start_s.to_numpy(), table.end_s.to_numpy()
    marks = seizures[list(BIPOLAR_NAMES)].to_numpy(bool)
    for subject, a, b, marked in zip(seizures.subject_id, seizures.start_s, seizures.stop_s, marks):
        overlaps = positives & (sid == subject) & (start < b) & (end > a)
        labels[np.ix_(overlaps, marked)] = 1
    return labels


# ---- shared pieces ------------------------------------------------------------------

def cap_positives(y: np.ndarray, max_positive: int = MAX_POSITIVE_ROWS, seed: int = RANDOM_STATE) -> np.ndarray:
    """Sorted indices keeping every negative and at most max_positive random positives."""
    y = np.asarray(y)
    pos = np.flatnonzero(y == 1)
    if len(pos) > max_positive:
        pos = np.random.default_rng(seed).choice(pos, max_positive, replace=False)
    return np.sort(np.r_[np.flatnonzero(y == 0), pos])


def max_over_valid(channel_scores: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Maximum per window over valid channels; windows with none get the lowest score seen, so they never alarm."""
    masked = np.where(valid, channel_scores, -np.inf)
    best = masked.max(axis=1)
    finite = best[np.isfinite(best)]
    return np.where(np.isfinite(best), best, finite.min() if finite.size else 0.0)


def check_out_dir(out_dir: Path) -> None:
    """Everything new goes under results/phase2/, leaving every earlier result alone."""
    root = OUT_DIR.resolve()
    if out_dir.resolve() != root and root not in out_dir.resolve().parents:
        raise SystemExit(f"refusing to write to {out_dir}: Phase 2 outputs must be inside {OUT_DIR}")


def _svc():
    return get_models()["SVC"]


# ---- folds --------------------------------------------------------------------------

def fit_predict_aggregated(X: np.ndarray, y: np.ndarray, folds: np.ndarray, trainable: np.ndarray, fold: int,
                           factory=_svc) -> tuple[int, np.ndarray, float]:
    """(fold, scores of the held-out windows, seconds)."""
    t0 = time.monotonic()
    train = trainable & (folds != fold)
    model = factory().fit(X[train], y[train])
    return fold, predict_scores(model, X[folds == fold]), time.monotonic() - t0


def fit_predict_channels(features: np.ndarray, labels: np.ndarray, valid: np.ndarray, folds: np.ndarray,
                         trainable: np.ndarray, eligible: np.ndarray, fold: int, factory=_svc):
    """(fold, (n_held_out, 18) scores with NaN where not scored, seconds, training rows)."""
    t0 = time.monotonic()
    usable = (labels >= 0) & valid & (trainable & (folds != fold))[:, None]
    win, ch = np.nonzero(usable)
    y = labels[win, ch].astype(int)
    keep = cap_positives(y)
    model = factory().fit(np.asarray(features[win[keep], ch[keep]], float), y[keep])

    held = np.flatnonzero(folds == fold)
    scored = valid[held] & eligible[held][:, None]
    out = np.full(scored.shape, np.nan, np.float32)
    w, c = np.nonzero(scored)
    if len(w):
        out[w, c] = predict_scores(model, np.asarray(features[held[w], c], float))
    return fold, out, time.monotonic() - t0, len(keep)


# ---- inputs -------------------------------------------------------------------------

def load_inputs(processed_dir: Path):
    """(table with folds and spike columns, channel features, spike features, channel_valid), checked for alignment."""
    table = pd.read_parquet(processed_dir / "feature_table.parquet")
    spike = pd.read_parquet(processed_dir / "spike_window_features.parquet")
    index = pd.read_parquet(processed_dir / "channel_index.parquet")
    channels = np.load(processed_dir / "channel_features.npy", mmap_mode="r")
    spike_channels = np.load(processed_dir / "spike_channel_features.npy", mmap_mode="r")
    valid = np.load(processed_dir / "channel_valid.npy")
    n = len(table)
    if not (len(spike) == len(index) == len(channels) == len(spike_channels) == len(valid) == n):
        raise ValueError("processed files are not row-aligned")
    if not ((index.subject_id.to_numpy() == table.subject_id.to_numpy()).all()
            and (index.window_index.to_numpy() == table.window_index.to_numpy()).all()):
        raise ValueError("channel_index does not match the feature table")
    return pd.concat([table, spike], axis=1), channels, spike_channels, valid


def check_a0(df: pd.DataFrame) -> dict:
    """Retrain fold 0 of the existing SVC on the rebuilt table and compare with the committed scores."""
    t0 = time.monotonic()
    train_mask = training_mask(df)
    train, held_out = df[train_mask & (df.fold != 0)], df[df.fold == 0]
    model = _svc().fit(train[FEATURE_SET_2], train.label)
    held_out = held_out.assign(score=predict_scores(model, held_out[FEATURE_SET_2]))

    committed = pd.read_parquet(COMMITTED_A0)
    committed = committed[committed.fold == 0].sort_values(["subject_id", "start_s"]).reset_index(drop=True)
    mine = held_out[PREDICTION_COLUMNS].sort_values(["subject_id", "start_s"]).reset_index(drop=True)
    same_rows = len(mine) == len(committed) and all(
        (mine[c].to_numpy() == committed[c].to_numpy()).all() for c in ["subject_id", "start_s", "end_s", "label", "eligible"])
    max_diff = float(np.abs(mine.score.to_numpy() - committed.score.to_numpy()).max()) if same_rows else float("nan")
    return {"same_windows_labels_eligibility": bool(same_rows), "max_abs_score_diff": max_diff, "tolerance": A0_TOLERANCE,
            "passed": bool(same_rows and max_diff <= A0_TOLERANCE), "seconds": time.monotonic() - t0}


def spike_feature_auroc(df: pd.DataFrame) -> pd.DataFrame:
    """Per fold, each spike feature's window AUROC used directly as a score (nothing fitted)."""
    usable = df[df.label.isin([0, 1]) & df.eligible]
    rows = []
    for column in SPIKE_COLUMNS:
        for fold, g in usable.groupby("fold"):
            g = g[np.isfinite(g[column])]
            if 0 < g.label.sum() < len(g):
                rows.append({"feature": column, "fold": fold, "auroc": roc_auc_score(g.label, g[column])})
    return pd.DataFrame(rows)


# ---- training -----------------------------------------------------------------------

def run_arm(arm: str, df: pd.DataFrame, channels, spike_channels, valid, n_jobs: int, out_dir: Path) -> list[dict]:
    """Train one arm on every fold, in parallel over folds; write its predictions; AUROC rows."""
    folds = df.fold.to_numpy()
    trainable = training_mask(df).to_numpy()
    fold_ids = list(range(N_SPLITS))
    pred_dir = out_dir / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    scores = np.full(len(df), np.nan)

    if arm in AGGREGATED:
        X, y = df[AGGREGATED[arm]].to_numpy(float), df.label.to_numpy()
        results = Parallel(n_jobs=n_jobs)(delayed(fit_predict_aggregated)(X, y, folds, trainable, f) for f in fold_ids)
        extra = {f: {"seconds": s} for f, _, s in results}
        for f, s, _ in results:
            scores[folds == f] = s
    else:
        features = channels if not PER_CHANNEL[arm] else np.concatenate([channels, spike_channels], axis=2)
        labels = channel_labels(df, load_channel_annotations()[0])
        results = Parallel(n_jobs=n_jobs)(delayed(fit_predict_channels)(features, labels, valid, folds, trainable,
                                                                         df.eligible.to_numpy(), f) for f in fold_ids)
        extra = {f: {"seconds": s, "n_train_rows": n} for f, _, s, n in results}
        channel_scores = np.full(valid.shape, np.nan, np.float32)
        for f, s, _, _ in results:
            channel_scores[folds == f] = s
        np.save(pred_dir / f"channel_scores_{arm}.npy", channel_scores)
        scored = np.isfinite(channel_scores)
        for f in fold_ids:
            scores[folds == f] = max_over_valid(channel_scores[folds == f], scored[folds == f])

    out = df.assign(score=scores)
    out[PREDICTION_COLUMNS].sort_values(["subject_id", "start_s"]).to_parquet(
        pred_dir / f"predictions_{arm}_{FEATURE_SET_NAME}.parquet", index=False)
    rows = []
    for f in fold_ids:
        row = evaluate(out[out.fold == f], FEATURE_SET_NAME, arm, f)
        rows.append({**row, **extra[f]})
        print(f"{arm} fold {f}: AUROC {row['auroc']:.3f} AUPRC {row['auprc']:.3f} ({extra[f]['seconds']:.0f} s)", flush=True)
    return rows


# ---- pilot benchmark ----------------------------------------------------------------

def benchmark(processed_dir: Path, out_dir: Path) -> dict:
    """Time one per-channel SVC at the planned size on real pilot rows.

    The two pilot recordings cannot fill the 10k positive cap with channel-specific
    positives, so for timing only every valid channel of a label-1 window is positive."""
    df, channels, spike_channels, valid = load_inputs(processed_dir)
    features = np.concatenate([channels, spike_channels], axis=2)
    usable = training_mask(df).to_numpy()[:, None] & valid
    win, ch = np.nonzero(usable)
    y = df.label.to_numpy()[win].astype(int)
    keep = cap_positives(y)
    X_train = np.asarray(features[win[keep], ch[keep]], float)
    t0 = time.monotonic()
    model = _svc().fit(X_train, y[keep])
    fit_s = time.monotonic() - t0
    rng = np.random.default_rng(0)
    w, c = np.nonzero(valid)
    pick = rng.choice(len(w), BENCHMARK_PREDICT_ROWS, replace=True)
    t0 = time.monotonic()
    predict_scores(model, np.asarray(features[w[pick], c[pick]], float))
    predict_s = time.monotonic() - t0
    fitted = model.estimator_.named_steps["model"]
    report = {"n_columns": X_train.shape[1], "n_train_rows_used": int(model.n_fit_samples_),
              "n_positive_rows": int((y[keep] == 1).sum()), "n_support_vectors": int(fitted.n_support_.sum()),
              "fit_s": fit_s, "predict_rows": BENCHMARK_PREDICT_ROWS, "predict_s": predict_s,
              "note": "labels for timing only; per-fold predictions run one process per fold"}
    (out_dir / "training_benchmark.json").write_text(json.dumps(report, indent=1))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    what = parser.add_mutually_exclusive_group(required=True)
    what.add_argument("--check-a0", action="store_true")
    what.add_argument("--arms", nargs="+", choices=ARMS)
    what.add_argument("--benchmark", action="store_true")
    parser.add_argument("--processed-dir", type=Path)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--n-jobs", type=int, default=N_SPLITS)
    args = parser.parse_args()
    check_out_dir(args.out_dir)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.benchmark:
        out_dir = args.out_dir / "pilot"
        out_dir.mkdir(exist_ok=True)
        print(json.dumps(benchmark(args.processed_dir or PILOT_DIR, out_dir), indent=1))
        return

    df, channels, spike_channels, valid = load_inputs(args.processed_dir or PROCESSED_DIR)
    df = add_folds(df)
    check_path = args.out_dir / "a0_check.json"
    if args.check_a0:
        result = check_a0(df)
        check_path.write_text(json.dumps(result, indent=1))
        print(json.dumps(result, indent=1))
        raise SystemExit(0 if result["passed"] else 1)

    if not (check_path.exists() and json.loads(check_path.read_text())["passed"]):
        raise SystemExit(f"{check_path} is missing or did not pass; run --check-a0 first")
    spike_feature_auroc(df).to_csv(args.out_dir / "spike_feature_auroc.csv", index=False)
    rows = []
    for arm in args.arms:
        rows += run_arm(arm, df, channels, spike_channels, valid, args.n_jobs, args.out_dir)
    pd.DataFrame(rows).to_csv(args.out_dir / "cv_auroc.csv", index=False)
    print(f"saved {args.out_dir}")


if __name__ == "__main__":
    main()
