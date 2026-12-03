"""C1 with causal temporal features, compared with the committed Phase 2 C1.

    .venv/bin/python -m modeling.temporal_c1 --confirm-real-data --stage gate       # causality checks and C1 reproduction
    .venv/bin/python -m modeling.temporal_c1 --confirm-real-data --stage pilot      # T-BD on fold 0, timing only
    .venv/bin/python -m modeling.temporal_c1 --confirm-real-data --stage train      # all folds of T-BD, T-B, T-D
    .venv/bin/python -m modeling.temporal_c1 --confirm-real-data --stage evaluate   # selection and comparison

Each stage needs its own approval and refuses to start unless the stage before it finished. Redirect the output to a
file: a shell pipeline can look like another modeling job to the resource guard.

EXPLORATORY AND PATIENT-CROSS-FITTED, NOT STRICTLY NESTED OR FULLY LEAKAGE-FREE. Thresholds and postprocessing for
fold f come from the other folds, exactly as for committed C1, but those folds' scores come from models trained on
fold f, and the threshold grid pools every fold's scores. Both models share these limits, so the comparison is
like-for-like. A positive result is internal evidence only.

Models (modeling.temporal_features): T-BD is the single primary candidate; T-B and T-D are descriptive ablations and
are never selected between. Training is modeling.phase2_features.fit_predict_channels with C1's folds, training rows,
training-only imputation and scaling, and SVC settings. Selection is modeling.phase1_froc.run_model with the Phase 2
grid. Event matching is modeling.events.match, unchanged.

The committed C1 baseline is results/phase2/predictions/predictions_C1_phase2.parquet with its own choices in
results/phase2/froc/selected.csv. It is never selected again for the all-patients analysis and is reported separately.

Primary success (T-BD against committed C1, majority protocol, 1 FA/h target), all required:
  short-seizure (< 60 s) sensitivity gain at matched FA/h of at least 3 points;
  paired patient-bootstrap 95% lower bound of that gain above 0;
  T-BD's pooled realised FA/h at its selected operating point of at most 1.10;
  95% lower bound of the overall-sensitivity difference at matched FA/h of at least -2 points.
Matched FA/h is the lower of the two models' realised FA/h. Bootstrap: 2,000 paired resamples of whole patients,
seed 0, without repeating selection. Everything else is descriptive, and patient-exclusion analyses are post hoc.

Outputs in --out-dir (default results/temporal_c1/): reproduction_check.csv, pilot.json, predictions/, cv_auroc.csv,
selected.csv, committed_c1.csv, comparison.csv, matched_fa.csv, duration_bins.csv, onset_bins.csv, per_fold.csv,
per_patient.csv, patient_influence.csv, primary_verdict.json, summary.md, run_manifest.json, run.log, checkpoints/.

Safeguards are modeling.short_fusion.ResourceGuard's: start with >= 3 GiB free, stop below 2 GiB free or above 6 GiB
swap, no write leaving under 1.5 GiB, stop when another modeling job is active; niced, single-threaded math
libraries, at most 3 workers, 2.5 h limit. Nothing is ever deleted.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import hashlib
import io
import json
import os
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed, parallel_config

from helsinki.paths import DATA_ROOT
from modeling import short_fusion as sf
from modeling import short_postprocess as sp
from modeling import temporal_features as tf
from modeling.common import N_SPLITS, RESULTS_DIR, add_folds, training_mask
from modeling.dual_threshold import N_BOOT, SEED
from modeling.events import FA_TARGETS, PostProcessing, load_all_annotations, postprocess_grid
from modeling.phase1_froc import load_assignments, protocol_timelines, run_model
from modeling.phase1_summary import md_table
from modeling.phase2_evaluate import MAX_REALISED_FA, METHOD, PROTOCOL_LIST, arm_tables, comparison_row
from modeling.phase2_features import (FEATURE_SET_NAME, PROCESSED_DIR, channel_labels, fit_predict_channels,
                                      load_channel_annotations, max_over_valid)
from modeling.protocols import MAJORITY, PROTOCOLS
from modeling.run_experiments import PREDICTION_COLUMNS, evaluate

LABEL = ("EXPLORATORY patient-cross-fitted evaluation, NOT strictly nested or fully leakage-free (selection-fold scores "
         "come from models that saw the held-out fold, and the threshold grid pools all folds)")

PHASE2_DIR = RESULTS_DIR / "phase2"
OUT_DIR = RESULTS_DIR / "temporal_c1"
BASELINE = "C1"
PRIMARY_MODEL = "T-BD"
MODEL_ORDER = ("T-BD", "T-B", "T-D")
PRIMARY_TARGET = 1.0
PRIMARY_FA_POINT = "lowest_realised"
MIN_SHORT_GAIN = 0.03
MIN_D_OVERALL = -0.02
EXCLUDED_PATIENT = 16
TOP_K_SHORT = 5
HIGH_CONTAMINATION_PATIENTS = (41, 5, 69, 14, 38)     # highest share of windows with a >= 50% seizure baseline
FIRST_BASELINE_WINDOW = 21                            # edge window 0 leaves windows 1-10 as the first full pool
EARLY_ONSET_S = 6 * FIRST_BASELINE_WINDOW + 12        # the decision time of that window
MATCH_STEPS = tuple(range(-40, 41))
GATE_FOLD = 0
GATE_TOLERANCE = 1e-6                                 # the Phase 2 reproduction tolerance
N_CROSS_PATIENT_PAIRS = 10
MAX_SECONDS = 2.5 * 3600
MAX_WORKERS = 3
STAGES = ("gate", "pilot", "train", "evaluate")
ALL_PATIENTS, EXCLUDE_EVAL, EXCLUDE_TOP, EXCLUDE_SELECTION = sf.ALL_PATIENTS, sf.EXCLUDE_EVAL, sf.EXCLUDE_TOP, sf.EXCLUDE_SELECTION
EXCLUDE_CONTAMINATED = "exclude_high_contamination_eval_only"
SHARED_SOURCES = ("phase2_features.py", "phase2_evaluate.py", "phase1_froc.py", "events.py", "protocols.py", "short_fusion.py",
                  "short_postprocess.py", "short_postprocess_rules.py", "dual_threshold.py", "models.py", "common.py")
TABLE_COLUMNS = ["subject_id", "window_index", "start_s", "end_s", "label", "eligible", "unusable"]


@dataclass(frozen=True)
class Spec:
    """Everything frozen before evaluation; part of each checkpoint's fingerprint."""
    models: tuple = MODEL_ORDER
    protocols: tuple = tuple(p.name for p in PROTOCOL_LIST)
    fa_targets: tuple = tuple(FA_TARGETS)
    configs: tuple = tuple(postprocess_grid())
    steps: tuple = MATCH_STEPS
    n_boot: int = N_BOOT
    seed: int = SEED
    excluded_patient: int = EXCLUDED_PATIENT
    top_k_short: int = TOP_K_SHORT
    high_contamination: tuple = HIGH_CONTAMINATION_PATIENTS
    min_short_gain: float = MIN_SHORT_GAIN
    max_realised_fa: float = MAX_REALISED_FA
    min_d_overall: float = MIN_D_OVERALL

    def as_dict(self) -> dict:
        d = dataclasses.asdict(self)
        d["configs"] = [dataclasses.astuple(c) for c in self.configs]
        return d


@dataclass
class Inputs:
    """One row per window, sorted by patient and window; `frame` has TABLE_COLUMNS and fold."""
    frame: pd.DataFrame
    c1: np.ndarray                       # (n_windows, 18, 68)
    valid: np.ndarray                    # (n_windows, 18)
    labels: np.ndarray                   # (n_windows, 18), modeling.phase2_features.channel_labels
    hashes: dict


def check_out_dir(out_dir: Path) -> None:
    """Inside results/, only results/temporal_c1* may be written."""
    out = Path(out_dir).resolve()
    root = RESULTS_DIR.resolve()
    if out == root or (root in out.parents and not out.relative_to(root).parts[0].startswith("temporal_c1")):
        raise SystemExit(f"refusing to write to {out}: only results/temporal_c1* is allowed inside results/")


def check_frozen_spec() -> None:
    actual = tf.spec_sha256()
    if actual != tf.FROZEN_SPEC_SHA256:
        raise SystemExit(f"the temporal feature definition changed: {actual} is not the frozen {tf.FROZEN_SPEC_SHA256}")


def _plain(value):
    return value.item() if isinstance(value, np.generic) else value


def plain_rows(rows: list[dict]) -> list[dict]:
    """JSON-ready copies that keep every float exactly."""
    return [{k: _plain(v) for k, v in r.items()} for r in rows]


# ---- loading ------------------------------------------------------------------------

def file_sha256(path: Path) -> str:
    with open(path, "rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def check_manifest(processed_dir: Path, phase2_dir: Path) -> dict:
    """Hashes of the processed matrices, refusing any file that differs from results/phase2/processed_manifest.csv."""
    manifest = pd.read_csv(Path(phase2_dir) / "processed_manifest.csv")
    hashes = {}
    for row in manifest.itertuples():
        name = Path(row.path_under_data_root).name
        sha = file_sha256(Path(processed_dir) / name)
        if sha != row.sha256:
            raise SystemExit(f"{name} has SHA-256 {sha}, not the Phase 2 file {row.sha256}")
        hashes[name] = sha
    return hashes


def load_inputs(processed_dir: Path = PROCESSED_DIR, phase2_dir: Path = PHASE2_DIR) -> Inputs:
    """The saved Phase 2 matrices, row-aligned exactly as modeling.phase2_features.load_inputs requires."""
    hashes = check_manifest(processed_dir, phase2_dir)
    table = pd.read_parquet(Path(processed_dir) / "feature_table.parquet", columns=TABLE_COLUMNS)
    index = pd.read_parquet(Path(processed_dir) / "channel_index.parquet")
    channels = np.load(Path(processed_dir) / "channel_features.npy", mmap_mode="r")
    spike = np.load(Path(processed_dir) / "spike_channel_features.npy", mmap_mode="r")
    valid = np.load(Path(processed_dir) / "channel_valid.npy")
    if not (len(table) == len(index) == len(channels) == len(spike) == len(valid)):
        raise ValueError("processed files are not row-aligned")
    if not ((index.subject_id.to_numpy() == table.subject_id.to_numpy()).all()
            and (index.window_index.to_numpy() == table.window_index.to_numpy()).all()):
        raise ValueError("channel_index does not match the feature table")
    frame = add_folds(table)
    labels = channel_labels(frame, load_channel_annotations()[0])
    return Inputs(frame, np.concatenate([channels, spike], axis=2), valid, labels, hashes)


def load_committed_c1(phase2_dir: Path, spec: Spec) -> tuple[pd.DataFrame, dict]:
    """(committed C1 predictions, {protocol: {target: {fold: (config, threshold)}}}), refusing another file."""
    path = Path(phase2_dir) / "predictions" / f"predictions_{BASELINE}_{FEATURE_SET_NAME}.parquet"
    if Path(phase2_dir).resolve() == PHASE2_DIR.resolve() and file_sha256(path) != sf.INPUT_SHA256[BASELINE]:
        raise SystemExit(f"{path} is not the committed Phase 2 file")
    assignments = {p: {t: load_assignments(Path(phase2_dir) / "froc", BASELINE, FEATURE_SET_NAME, p, t)[METHOD] for t in spec.fa_targets}
                   for p in spec.protocols}
    return pd.read_parquet(path).sort_values(["subject_id", "start_s"]).reset_index(drop=True), assignments


# ---- causality checks ---------------------------------------------------------------

def _difference(a: np.ndarray, b: np.ndarray) -> tuple[int, float]:
    """Cells that differ (NaN against NaN is equal) and the largest absolute difference among finite pairs."""
    if a.shape != b.shape:
        return -1, float("inf")
    x, y = a.ravel(), b.ravel()
    same_nan = np.isnan(x) & np.isnan(y)
    different = ~same_nan & (x != y)
    finite = np.isfinite(x) & np.isfinite(y)
    return int(different.sum()), float(np.abs(x[finite] - y[finite]).max()) if finite.any() else 0.0


def _perturbed(rng, base: np.ndarray, eligible: np.ndarray, valid: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return (rng.lognormal(0.0, 3.0, base.shape).astype(base.dtype), rng.random(eligible.shape) < 0.5, rng.random(valid.shape) < 0.5)


def causality_checks(base: np.ndarray, subject_id: np.ndarray, window_index: np.ndarray, eligible: np.ndarray, valid: np.ndarray,
                     seed: int = 0, n_pairs: int = N_CROSS_PATIENT_PAIRS, compute=None, tick=None) -> pd.DataFrame:
    """Future perturbation, truncation and cross-patient checks on the saved matrices; each must leave features identical.

    A control perturbs a window before the cut and must change the features, showing that the checks can fail."""
    compute = tf.temporal_features if compute is None else compute
    rng = np.random.default_rng(seed)
    subjects = np.unique(subject_id)
    rows = []

    def add(kind, subject, cut, cells, n_different, max_diff, passed):
        rows.append({"kind": "causality", "item": kind, "subject_id": int(subject), "cut": int(cut), "n_cells": int(cells),
                     "n_different": int(n_different), "max_abs_difference": max_diff, "passed": bool(passed)})

    def on(rows_of, b=None, e=None, v=None):
        return compute(base[rows_of] if b is None else b, subject_id[rows_of], window_index[rows_of],
                       eligible[rows_of] if e is None else e, valid[rows_of] if v is None else v)

    for i, subject in enumerate(subjects):
        if tick is not None:
            tick()
        p = np.flatnonzero(subject_id == subject)
        full = on(p)
        n = len(p)
        cut = int(rng.integers(n // 4, 3 * n // 4 + 1)) if n >= 4 else n

        b, e, v = base[p].copy(), eligible[p].copy(), valid[p].copy()
        new_b, new_e, new_v = _perturbed(rng, b[cut:], e[cut:], v[cut:])
        b[cut:], e[cut:], v[cut:] = new_b, new_e, new_v
        d, m = _difference(on(p, b, e, v)[:cut], full[:cut])
        add("future_perturbation", subject, cut, full[:cut].size, d, m, d == 0)

        d, m = _difference(on(p[:cut])[:cut], full[:cut])
        add("truncation", subject, cut, full[:cut].size, d, m, d == 0)

        d2_columns = list(range(tf.BLOCKS.index("D2") * tf.N_BASE, (tf.BLOCKS.index("D2") + 1) * tf.N_BASE))
        if cut < n and cut >= 2 and np.isfinite(full[cut][:, d2_columns]).any():     # window cut-2 feeds D2 of window cut
            b = base[p].copy()
            b[cut - 2] = b[cut - 2] * 2 + 1
            d, m = _difference(on(p, b)[cut], full[cut])
            add("past_perturbation_control", subject, cut, full[cut].size, d, m, d > 0)

    for a_subject, b_subject in list(zip(subjects[:-1], subjects[1:]))[:n_pairs]:
        if tick is not None:
            tick()
        for changed, kept in ((a_subject, b_subject), (b_subject, a_subject)):
            first, second = (changed, kept) if changed == a_subject else (kept, changed)
            rows_of = np.r_[np.flatnonzero(subject_id == first), np.flatnonzero(subject_id == second)]
            changed_rows = subject_id[rows_of] == changed
            b, e, v = base[rows_of].copy(), eligible[rows_of].copy(), valid[rows_of].copy()
            b[changed_rows], e[changed_rows], v[changed_rows] = _perturbed(rng, b[changed_rows], e[changed_rows], v[changed_rows])
            joint = on(rows_of, b, e, v)[~changed_rows]
            alone = on(np.flatnonzero(subject_id == kept))
            d, m = _difference(joint, alone)
            add("cross_patient", kept, -1, alone.size, d, m, d == 0)
    return pd.DataFrame(rows)


# ---- training -----------------------------------------------------------------------

def train_folds(features: np.ndarray, inputs: Inputs, folds, n_jobs: int, factory=None) -> list:
    """[(fold, held-out channel scores, seconds, training rows)]; C1's own training code with this model's columns."""
    frame = inputs.frame
    arguments = (features, inputs.labels, inputs.valid, frame.fold.to_numpy(), training_mask(frame).to_numpy(), frame.eligible.to_numpy(bool))
    extra = () if factory is None else (factory,)
    with parallel_config(backend="loky", inner_max_num_threads=1):
        return Parallel(n_jobs=n_jobs)(delayed(fit_predict_channels)(*arguments, int(f), *extra) for f in folds)


def _fold_path(ckpt: Path, model: str, fold: int) -> Path:
    return Path(ckpt) / f"{model}__fold{fold}.npy"


def store_fold(ckpt: Path, fp: str, model: str, fold: int, scores: np.ndarray, seconds: float, n_rows: int, guard) -> None:
    buffer = io.BytesIO()
    np.save(buffer, scores)
    data = buffer.getvalue()
    path = _fold_path(ckpt, model, fold)
    sf.atomic_write(path, data, guard)
    sf.write_json(path.with_suffix(".json"), {"fingerprint": fp, "result": {"seconds": seconds, "n_train_rows": int(n_rows),
                                                                            "sha256": hashlib.sha256(data).hexdigest()}}, guard)


def load_fold(ckpt: Path, fp: str, model: str, fold: int, n_held_out: int):
    """(scores, info) of a finished fold, or None; a damaged or mismatched file is refused."""
    path = _fold_path(ckpt, model, fold)
    info = sf.load_checkpoint(path.with_suffix(".json"), fp)
    if info is None or not path.exists():
        return None
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != info["sha256"]:
        raise SystemExit(f"{path} does not match its checkpoint")
    scores = np.load(io.BytesIO(data))
    if len(scores) != n_held_out:
        raise SystemExit(f"{path} has {len(scores)} rows, expected {n_held_out}")
    return scores, info


def predictions_frame(frame: pd.DataFrame, channel_scores: np.ndarray) -> pd.DataFrame:
    """The Phase 2 prediction columns, one window score per row, the maximum over scored channels fold by fold."""
    fold = frame.fold.to_numpy()
    scored = np.isfinite(channel_scores)
    scores = np.full(len(frame), np.nan)
    for f in np.unique(fold):
        scores[fold == f] = max_over_valid(channel_scores[fold == f], scored[fold == f])
    return frame.assign(score=scores)[PREDICTION_COLUMNS].sort_values(["subject_id", "start_s"]).reset_index(drop=True)


def finish_model(model: str, inputs: Inputs, ckpt: Path, fp: str, out_dir: Path, guard) -> list[dict]:
    """Writes one model's channel scores and predictions from its fold checkpoints; returns its window metrics."""
    frame = inputs.frame
    fold = frame.fold.to_numpy()
    channel_scores = np.full(inputs.valid.shape, np.nan, np.float32)
    for f in np.unique(fold):
        stored = load_fold(ckpt, fp, model, int(f), int((fold == f).sum()))
        if stored is None:
            raise SystemExit(f"{model} fold {f} has not been trained")
        channel_scores[fold == f] = stored[0]
    directory = Path(out_dir) / "predictions"
    directory.mkdir(parents=True, exist_ok=True)
    buffer = io.BytesIO()
    np.save(buffer, channel_scores)
    sf.atomic_write(directory / f"channel_scores_{model}.npy", buffer.getvalue(), guard)
    pred = predictions_frame(frame, channel_scores)
    buffer = io.BytesIO()
    pred.to_parquet(buffer, index=False)
    sf.atomic_write(directory / f"predictions_{model}.parquet", buffer.getvalue(), guard)
    return [evaluate(pred[pred.fold == f], "temporal", model, int(f)) for f in np.unique(fold)]


# ---- reproduction gate --------------------------------------------------------------

def spec_checks(spec: Spec) -> list[dict]:
    expected = {"T-BD": 104, "T-B": 80, "T-D": 92, BASELINE: 68}
    return [{"kind": "spec", "item": f"n_features_{m}", "actual": tf.n_model_features(m), "expected": e, "passed": tf.n_model_features(m) == e}
            for m, e in expected.items() if m == BASELINE or m in spec.models]


def training_gate(inputs: Inputs, committed_scores: np.ndarray, fold: int, n_jobs: int, factory=None) -> list[dict]:
    """Retrains the original C1 on one fold, with no temporal column, and compares every channel score with Phase 2."""
    fold_mask = inputs.frame.fold.to_numpy() == fold
    (_, scores, seconds, n_rows), = train_folds(tf.assemble(inputs.c1, None, BASELINE), inputs, [fold], max(n_jobs, 2), factory)
    expected = committed_scores[fold_mask]
    same_nan = bool((np.isnan(scores) == np.isnan(expected)).all())
    finite = np.isfinite(expected) & np.isfinite(scores)
    difference = float(np.abs(scores[finite].astype(float) - expected[finite].astype(float)).max()) if finite.any() else 0.0
    return [{"kind": "c1_training", "item": f"fold{fold}_same_scored_cells", "actual": same_nan, "expected": True, "passed": same_nan},
            {"kind": "c1_training", "item": f"fold{fold}_max_abs_score_difference", "actual": difference, "expected": 0.0,
             "tolerance": GATE_TOLERANCE, "passed": same_nan and difference <= GATE_TOLERANCE},
            {"kind": "c1_training", "item": f"fold{fold}_n_scored_cells", "actual": int(finite.sum()), "expected": int(np.isfinite(expected).sum()),
             "passed": int(finite.sum()) == int(np.isfinite(expected).sum())},
            {"kind": "c1_training", "item": f"fold{fold}_info", "actual": f"{seconds:.0f} s, {n_rows} training rows", "expected": "", "passed": True}]


def evaluation_gate(annotations: dict, spec: Spec, phase2_dir: Path) -> list[dict]:
    """The committed C1 predictions through selection and event matching again; every value must equal Phase 2."""
    selected = pd.read_csv(Path(phase2_dir) / "froc" / "selected.csv")
    committed_metrics = pd.read_csv(Path(phase2_dir) / "comparison.csv")
    pred, _ = load_committed_c1(phase2_dir, spec)
    protocols = [PROTOCOLS[p] for p in sorted(spec.protocols, key=lambda p: p != "majority")]
    new_rows = run_model(pred, annotations, protocols, list(spec.configs), spec.fa_targets)["selected"]
    rows = []

    def add(kind, item, actual, expected, passed):
        rows.append({"kind": kind, "item": item, "actual": actual, "expected": expected, "passed": bool(passed)})

    new = pd.DataFrame(new_rows)
    old = selected[(selected.model == BASELINE) & selected.protocol.isin(spec.protocols) & selected.fa_target.isin(spec.fa_targets)]
    merged = new.merge(old, on=["protocol", "fa_target", "method", "fold"], how="outer", suffixes=("", "_phase2"), indicator="merge_state")
    for r in merged.itertuples():
        name = f"{r.protocol}/{r.fa_target:g}/{r.method}/fold{r.fold}"
        if r.merge_state != "both":
            add("c1_selection", f"{name}/row_present", r.merge_state, "both", False)
            continue
        add("c1_selection", f"{name}/config", r.config, r.config_phase2, r.config == r.config_phase2)
        for c in sf.GATE_SELECTION_NUMERIC:
            actual, expected = getattr(r, c), getattr(r, f"{c}_phase2")
            add("c1_selection", f"{name}/{c}", actual, expected, sf._same_value(actual, expected))
    for protocol in protocols:
        for target in spec.fa_targets:
            assignment = rows_assignment(new_rows, protocol.name, target)
            tables = arm_tables(pred, annotations, protocol, assignment)
            metric = comparison_row(BASELINE, "same", False, protocol.name, target, tables, tables, n_boot=1)
            ref = committed_metrics[(committed_metrics.arm == BASELINE) & (committed_metrics.reference == "A0")
                                    & (committed_metrics.protocol == protocol.name) & np.isclose(committed_metrics.fa_target, target)]
            name = f"{protocol.name}/{target:g}"
            if len(ref) != 1:
                add("c1_metric", f"{name}/row_present", len(ref), 1, False)
                continue
            for field in sf.GATE_METRICS:
                add("c1_metric", f"{name}/{field}", metric[field], ref.iloc[0][field], sf._same_value(metric[field], ref.iloc[0][field]))
    return rows


def run_gate(inputs: Inputs, annotations: dict, spec: Spec, phase2_dir: Path, n_jobs: int, guard, factory=None) -> pd.DataFrame:
    """Causality on the saved matrices, the original C1 retrained on one fold, and the committed C1 evaluation."""
    frame = inputs.frame
    causal = causality_checks(tf.base_values(inputs.c1), frame.subject_id.to_numpy(), frame.window_index.to_numpy(), frame.eligible.to_numpy(bool),
                              inputs.valid, tick=guard.check)
    committed_scores = np.load(Path(phase2_dir) / "predictions" / f"channel_scores_{BASELINE}.npy")
    if len(committed_scores) != len(frame):
        raise SystemExit("committed channel scores are not row-aligned with the feature table")
    guard.check()
    trained = training_gate(inputs, committed_scores, GATE_FOLD, n_jobs, factory)
    guard.check()
    return pd.concat([pd.DataFrame(spec_checks(spec)), causal, pd.DataFrame(trained), pd.DataFrame(evaluation_gate(annotations, spec, phase2_dir))],
                     ignore_index=True)


# ---- selection ----------------------------------------------------------------------

def rows_assignment(rows: list[dict], protocol: str, target: float) -> dict:
    """{fold: (config, threshold)} of the postprocessed choices in modeling.phase1_froc.run_model's selected rows."""
    return {int(r["fold"]): (PostProcessing(int(r["smooth"]), int(r["min_duration_s"]), int(r["merge_gap_s"])), float(r["threshold"]))
            for r in rows if r["method"] == METHOD and r["protocol"] == protocol and np.isclose(r["fa_target"], target)}


def selection_task(name: str, pred: pd.DataFrame, annotations: dict, protocol_names, configs, fa_targets) -> tuple[str, list[dict]]:
    protocols = [PROTOCOLS[p] for p in sorted(protocol_names, key=lambda p: p != "majority")]
    return name, plain_rows(run_model(pred, annotations, protocols, list(configs), fa_targets)["selected"])


def without_patient(pred: pd.DataFrame, patient: int) -> pd.DataFrame:
    return pred[pred.subject_id != patient].reset_index(drop=True)


def selection_jobs(preds: dict, annotations: dict, spec: Spec) -> list[tuple]:
    """Selections to run: each model on all patients; each model and C1 with the excluded patient removed (majority only)."""
    jobs = [(m, preds[m], annotations, spec.protocols, spec.configs, spec.fa_targets) for m in spec.models]
    if MAJORITY.name in spec.protocols:
        jobs += [(f"{m}__without_patient", without_patient(preds[m], spec.excluded_patient), annotations, (MAJORITY.name,), spec.configs, spec.fa_targets)
                 for m in (BASELINE, *spec.models)]
    return jobs


# ---- comparison ---------------------------------------------------------------------

def restrict_curve(curve: sf.Curve, subjects: np.ndarray, excluded) -> sf.Curve:
    keep = ~np.isin(subjects, list(excluded))
    return sf.Curve(curve.steps, curve.detected[:, keep], curve.detected_short[:, keep], curve.false_alarms[:, keep], curve.n_events[keep],
                    curve.n_short[keep], curve.hours[keep])


def compare(name: str, a: dict, r: dict, protocol: str, target: float, analysis: str, spec: Spec, excluded=()) -> dict:
    row = comparison_row(name, BASELINE, False, protocol, target, a, r, spec.n_boot)
    row.update(analysis=analysis, n_patients=len(a["table"]), excluded_patients=" ".join(map(str, excluded)), post_hoc=analysis != ALL_PATIENTS,
               stage=LABEL, role="primary" if name == PRIMARY_MODEL else "descriptive ablation",
               d_sensitivity_short=row["sensitivity_short_arm"] - row["sensitivity_short_ref"])
    row["primary"], row["success"] = False, None
    return row


def fold_rows(name: str, t: dict, ref: dict, assignment: dict) -> list[dict]:
    ev, base = t["events"].set_index("event_row"), ref["events"].set_index("event_row")
    p, q = t["patients"], ref["patients"]
    detected, reference = ev.detected.to_numpy(bool), base.detected.reindex(ev.index).to_numpy(bool)
    short = ev.duration_s.to_numpy() < sp.SHORT_S
    rows = []
    for fold, (cfg, threshold) in assignment.items():
        in_fold = ev.fold.to_numpy() == fold
        pf, qf = p[p.fold == fold], q[q.fold == fold]
        n, n_short = int(in_fold.sum()), int((in_fold & short).sum())
        rows.append({"method": name, "fold": fold, "config": cfg.name, "threshold": threshold, "n_events": n, "n_events_short": n_short,
                     "n_detected": int(detected[in_fold].sum()), "n_detected_ref": int(reference[in_fold].sum()),
                     "n_detected_short": int(detected[in_fold & short].sum()), "n_detected_short_ref": int(reference[in_fold & short].sum()),
                     "fa_per_h": pf.n_false_alarms_protocol.sum() / pf.hours_protocol.sum(),
                     "fa_per_h_ref": qf.n_false_alarms_protocol.sum() / qf.hours_protocol.sum()})
    return rows


def onset_rows(tables: dict, spec: Spec) -> list[dict]:
    """Detected counts by whether the event starts before the first possible baseline. Counts only."""
    rows = []
    base = tables[BASELINE]["events"].set_index("event_row").sort_index()
    for method, t in tables.items():
        e = t["events"].set_index("event_row").loc[base.index]
        for name, mask in ((f"onset < {EARLY_ONSET_S} s", base.start_s.to_numpy() < EARLY_ONSET_S), (f"onset >= {EARLY_ONSET_S} s", base.start_s.to_numpy() >= EARLY_ONSET_S)):
            rows.append({"method": method, "scope": name, "n_events": int(mask.sum()), "n_detected": int(e.detected.to_numpy(bool)[mask].sum()),
                         "n_detected_ref": int(base.detected.to_numpy(bool)[mask].sum())})
    return rows


def committed_row(t: dict, protocol: str, target: float) -> dict:
    row = comparison_row(BASELINE, "same", False, protocol, target, t, t, n_boot=1)
    keep = ["protocol", "fa_target", "sensitivity_arm", "sensitivity_short_arm", "fa_per_h_arm", "latency_median_arm_s", "seizure_patients_none_detected_arm"]
    return {"model": "C1 committed (Phase 2)", **{k: row[k] for k in keep}}


def primary_verdict(matched: pd.DataFrame, comparison: pd.DataFrame, spec: Spec) -> dict:
    """Each pre-specified criterion on its own, then whether all of them hold."""
    m = matched[(matched.method == PRIMARY_MODEL) & (matched.protocol == MAJORITY.name) & np.isclose(matched.fa_target, PRIMARY_TARGET)
                & (matched.analysis == ALL_PATIENTS) & (matched.fa_point == PRIMARY_FA_POINT)]
    c = comparison[(comparison.arm == PRIMARY_MODEL) & (comparison.protocol == MAJORITY.name) & np.isclose(comparison.fa_target, PRIMARY_TARGET)
                   & (comparison.analysis == ALL_PATIENTS)]
    if len(m) != 1 or len(c) != 1:
        raise ValueError("expected exactly one primary matched-FA row and one primary comparison row")
    gain, low, overall_low = float(m.d_sensitivity_short.iloc[0]), float(m.d_sensitivity_short_ci_low.iloc[0]), float(m.d_sensitivity_ci_low.iloc[0])
    realised = float(c.fa_per_h_arm.iloc[0])
    criteria = {"short_gain_at_least_min": gain >= spec.min_short_gain - 1e-12, "short_gain_ci_low_above_0": low > 0,
                "realised_fa_per_h_within_limit": realised <= spec.max_realised_fa, "overall_ci_low_at_least_min": overall_low >= spec.min_d_overall}
    return {"model": PRIMARY_MODEL, "reference": "C1 committed (Phase 2)", "protocol": MAJORITY.name, "fa_target": PRIMARY_TARGET, "matched_fa_per_h": float(m.fa_value.iloc[0]),
            "d_sensitivity_short": gain, "d_sensitivity_short_ci_low": low, "d_sensitivity_short_ci_high": float(m.d_sensitivity_short_ci_high.iloc[0]),
            "d_sensitivity": float(m.d_sensitivity.iloc[0]), "d_sensitivity_ci_low": overall_low, "d_sensitivity_ci_high": float(m.d_sensitivity_ci_high.iloc[0]),
            "realised_fa_per_h": realised, "criteria": {k: bool(v) for k, v in criteria.items()}, "success": bool(all(criteria.values())), "stage": LABEL}


def final_tables(preds: dict, annotations: dict, selections: dict, committed: dict, spec: Spec, guard) -> dict:
    """Every table from the finished selections. Nothing is chosen here."""
    subjects = np.sort(preds[BASELINE].subject_id.unique())
    comparison, matched, duration, onset, per_fold, per_patient, influence, baseline_rows = [], [], [], [], [], [], [], []

    def add_matched(curves, target, key, analysis, excluded=()):
        chosen = {m: (restrict_curve(c, subjects, excluded) if len(excluded) else c) for m, c in curves.items()}
        matched.extend({**key, "analysis": analysis, **r} for r in sp.matched_rows(chosen, BASELINE, 0, target, spec.n_boot, spec.seed))

    for name in spec.protocols:
        protocol = PROTOCOLS[name]
        for target in spec.fa_targets:
            guard.check()
            key = {"protocol": name, "fa_target": target, "stage": LABEL}
            assignments = {BASELINE: committed[name][target], **{m: rows_assignment(selections[m], name, target) for m in spec.models}}
            timelines, tables, curves = {}, {}, {}
            for method, assignment in assignments.items():
                timelines[method], events = protocol_timelines(preds[method], annotations, protocol, {c.smooth for c, _ in assignment.values()})
                tables[method] = sf.timeline_tables(timelines[method], events, assignment, protocol)
                curves[method] = sf.scored_curve(timelines[method], events, assignment, sf.reference_grid(timelines[method], assignment), protocol,
                                                 spec.steps, subjects)
            reference = tables[BASELINE]
            baseline_rows.append(committed_row(reference, name, target))
            for method in spec.models:
                t = tables[method]
                comparison.append(compare(method, t, reference, name, target, ALL_PATIENTS, spec))
                per_fold += [{**key, **r} for r in fold_rows(method, t, reference, assignments[method])]
                per_patient.append(sf.per_patient_frame(t, reference, {**key, "method": method}))
                influence += [{**key, "method": method, "reference": BASELINE, **r} for r in sf.influence_rows(t, reference)]
            per_patient.append(sf.per_patient_frame(reference, reference, {**key, "method": BASELINE}))
            per_fold += [{**key, **r} for r in fold_rows(BASELINE, reference, reference, assignments[BASELINE])]
            add_matched(curves, target, key, ALL_PATIENTS)

            top = (reference["table"].sort_values(["n_events_short", "subject_id"], ascending=[False, True]).head(spec.top_k_short).subject_id.astype(int).tolist())
            analyses = ((EXCLUDE_EVAL, [spec.excluded_patient]), (EXCLUDE_TOP, top), (EXCLUDE_CONTAMINATED, list(spec.high_contamination)))
            for analysis, excluded in analyses:
                for method in spec.models:
                    comparison.append(compare(method, sf.restrict(tables[method], excluded), sf.restrict(reference, excluded), name, target, analysis, spec, excluded))
                if name == MAJORITY.name:
                    add_matched(curves, target, key, analysis, excluded)
            duration += [{**key, **r} for r in sp.duration_table({m: tables[m] for m in assignments}, spec, BASELINE)]
            onset += [{**key, **r} for r in onset_rows({m: tables[m] for m in assignments}, spec)]

    if MAJORITY.name in spec.protocols:
        for target in spec.fa_targets:
            guard.check()
            key = {"protocol": MAJORITY.name, "fa_target": target, "stage": LABEL}
            without = [BASELINE, *spec.models]
            remaining = np.sort(np.setdiff1d(subjects, [spec.excluded_patient]))
            frames = {m: without_patient(preds[m], spec.excluded_patient) for m in without}
            assignments = {m: rows_assignment(selections[f"{m}__without_patient"], MAJORITY.name, target) for m in without}
            tables, curves = {}, {}
            for m in without:
                timelines, events = protocol_timelines(frames[m], annotations, MAJORITY, {c.smooth for c, _ in assignments[m].values()})
                tables[m] = sf.timeline_tables(timelines, events, assignments[m], MAJORITY)
                curves[m] = sf.scored_curve(timelines, events, assignments[m], sf.reference_grid(timelines, assignments[m]), MAJORITY, spec.steps, remaining)
            for m in spec.models:
                comparison.append(compare(m, tables[m], tables[BASELINE], MAJORITY.name, target, EXCLUDE_SELECTION, spec, [spec.excluded_patient]))
            matched.extend({**key, "analysis": EXCLUDE_SELECTION, **r} for r in sp.matched_rows(curves, BASELINE, 0, target, spec.n_boot, spec.seed))

    comparison_table, matched_table = pd.DataFrame(comparison), pd.DataFrame(matched)
    comparison_table["primary"] = (comparison_table.arm == PRIMARY_MODEL) & (comparison_table.protocol == MAJORITY.name) \
        & np.isclose(comparison_table.fa_target, PRIMARY_TARGET) & (comparison_table.analysis == ALL_PATIENTS)
    selected = pd.concat([pd.DataFrame(rows).assign(run=name, stage=LABEL) for name, rows in selections.items()], ignore_index=True)
    return {"comparison.csv": comparison_table, "matched_fa.csv": matched_table, "duration_bins.csv": pd.DataFrame(duration), "onset_bins.csv": pd.DataFrame(onset),
            "per_fold.csv": pd.DataFrame(per_fold), "per_patient.csv": pd.concat(per_patient, ignore_index=True), "patient_influence.csv": pd.DataFrame(influence),
            "selected.csv": selected, "committed_c1.csv": pd.DataFrame(baseline_rows)}


def summary_text(tables: dict, verdict: dict) -> str:
    show = ["arm", "role", "protocol", "fa_target", "analysis", "sensitivity_arm", "sensitivity_ref", "d_sensitivity_ci_low", "sensitivity_short_arm",
            "sensitivity_short_ref", "d_sensitivity_short_ci_low", "d_sensitivity_short_ci_high", "fa_per_h_arm", "fa_per_h_ref"]
    state = "met" if verdict["success"] else "not met"
    return (f"# C1 with causal temporal features\n\n**{LABEL}.**\n\nPrimary rule (T-BD against committed C1, majority, 1 FA/h target, short seizures at matched FA/h): **{state}**.\n\n"
            f"```\n{json.dumps(verdict, indent=1)}\n```\n\nCommitted C1, reported separately:\n\n" + md_table(tables["committed_c1.csv"]) +
            "\n\nT-B and T-D are descriptive ablations, and patient-exclusion analyses are post hoc.\n\n" + md_table(tables["comparison.csv"][show]) + "\n")


# ---- the run ------------------------------------------------------------------------

class GateFailed(SystemExit):
    pass


def fingerprint(spec: Spec, input_hashes: dict, source_hashes: dict) -> str:
    text = json.dumps({"spec": spec.as_dict(), "inputs": input_hashes, "source": source_hashes, "features": tf.spec_sha256()}, sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()


def source_hashes() -> dict:
    here = Path(__file__)
    return {p.name: file_sha256(p) for p in (here, here.with_name("temporal_features.py"), *(here.with_name(n) for n in SHARED_SOURCES))}


def temporal_block(inputs: Inputs) -> np.ndarray:
    frame = inputs.frame
    return tf.temporal_features(tf.base_values(inputs.c1), frame.subject_id.to_numpy(), frame.window_index.to_numpy(), frame.eligible.to_numpy(bool), inputs.valid)


def _pending(ckpt: Path, fp: str, frame: pd.DataFrame, model: str, folds) -> list[int]:
    fold = frame.fold.to_numpy()
    return [int(f) for f in folds if load_fold(ckpt, fp, model, int(f), int((fold == f).sum())) is None]


def train_pending(model: str, folds, inputs: Inputs, temporal: np.ndarray, ckpt: Path, fp: str, n_jobs: int, guard, log, factory=None) -> None:
    """Trains the unfinished folds of one model, n_jobs at a time, checkpointing each."""
    pending = _pending(ckpt, fp, inputs.frame, model, folds)
    if not pending:
        return
    features = tf.assemble(inputs.c1, temporal, model)
    for i in range(0, len(pending), n_jobs):
        guard.check()
        chunk = pending[i:i + n_jobs]
        for fold, scores, seconds, n_rows in train_folds(features, inputs, chunk, n_jobs, factory):
            store_fold(ckpt, fp, model, fold, scores, seconds, n_rows, guard)
            log(f"{model} fold {fold}: {seconds:.0f} s, {n_rows} training rows")


def run_stage(stage: str, inputs: Inputs, annotations: dict, spec: Spec, out_dir: Path, phase2_dir: Path, guard, n_jobs: int = MAX_WORKERS,
              factory=None, rerun_reason: str | None = None) -> str:
    """Runs one stage. Returns gate_passed, pilot_complete, train_complete, complete or stopped."""
    if stage not in STAGES:
        raise SystemExit(f"unknown stage {stage}")
    if n_jobs > MAX_WORKERS:
        raise SystemExit(f"at most {MAX_WORKERS} workers are allowed")
    check_out_dir(out_dir)
    check_frozen_spec()
    out_dir = Path(out_dir)
    ckpt = out_dir / "checkpoints"
    ckpt.mkdir(parents=True, exist_ok=True)
    sources = source_hashes()
    fp = fingerprint(spec, inputs.hashes, sources)
    manifest_path = out_dir / "run_manifest.json"
    previous = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    if previous.get("status") == "complete":
        raise SystemExit(f"{out_dir} already holds a complete run; a rerun needs a new --out-dir and --rerun-reason")

    def log(message: str) -> None:
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {message}\n"
        print(line, end="", flush=True)
        guard.check_write(len(line.encode()))
        with open(out_dir / "run.log", "ab") as handle:
            handle.write(line.encode())

    meter = sp.ResourceMeter(guard)

    def manifest(status: str, **extra) -> None:
        head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=Path(__file__).parent).stdout.strip()
        sf.write_json(manifest_path, {"status": status, "stage_requested": stage, "label": LABEL, "spec": spec.as_dict(), "input_sha256": inputs.hashes,
                                      "source_sha256": sources, "feature_spec_sha256": tf.spec_sha256(), "fingerprint": fp, "git_head": head,
                                      "rerun_reason": rerun_reason, "n_jobs": n_jobs, "resources": meter.as_dict(), **extra}, guard)

    def stored(name: str):
        return sf.load_checkpoint(ckpt / name, fp)

    folds = sorted(int(f) for f in inputs.frame.fold.unique())
    try:
        guard.check_start()
        with meter:
            manifest("running")
            with guard.watching():
                gate = stored("gate.json")
                if gate is None and stage != "gate":
                    raise SystemExit("run and review --stage gate first")
                if gate is None:
                    log("gate: causality checks on the saved matrices, original C1 on one fold, committed C1 evaluation")
                    check = run_gate(inputs, annotations, spec, phase2_dir, min(n_jobs, 2), guard, factory).assign(stage=LABEL)
                    sf.atomic_write(out_dir / "reproduction_check.csv", check.to_csv(index=False).encode(), guard)
                    gate = {"passed": bool(check.passed.all()), "n_compared": len(check), "n_by_kind": {str(k): int(v) for k, v in check.kind.value_counts().items()}}
                    sf.write_json(ckpt / "gate.json", {"fingerprint": fp, "result": gate}, guard)
                log(f"gate: {'passed' if gate['passed'] else 'FAILED'} ({gate['n_compared']} values)")
                if not gate["passed"]:
                    raise GateFailed("the gate failed; see reproduction_check.csv")
                if stage == "gate":
                    manifest("gate_passed", gate=gate)
                    return "gate_passed"

                pilot = stored("pilot.json")
                if pilot is None and stage != "pilot":
                    raise SystemExit("run and review --stage pilot first")
                temporal = None
                if pilot is None:
                    temporal = temporal_block(inputs)
                    train_pending(PRIMARY_MODEL, [GATE_FOLD], inputs, temporal, ckpt, fp, 2, guard, log, factory)
                    info = load_fold(ckpt, fp, PRIMARY_MODEL, GATE_FOLD, int((inputs.frame.fold == GATE_FOLD).sum()))[1]
                    pilot = {"model": PRIMARY_MODEL, "fold": GATE_FOLD, **info}
                    sf.write_json(ckpt / "pilot.json", {"fingerprint": fp, "result": pilot}, guard)
                    sf.write_json(out_dir / "pilot.json", pilot, guard)
                if stage == "pilot":
                    manifest("pilot_complete", gate=gate, pilot=pilot)
                    return "pilot_complete"

                training_done = stored("train.json")
                if training_done is None and stage != "train":
                    raise SystemExit("run and review --stage train first")
                if training_done is None:
                    temporal = temporal_block(inputs) if temporal is None else temporal
                    n_units = len(spec.models) * len(folds)
                    done_before = sum(len(folds) - len(_pending(ckpt, fp, inputs.frame, m, folds)) for m in spec.models)
                    started = time.time()
                    for model in spec.models:
                        train_pending(model, folds, inputs, temporal, ckpt, fp, n_jobs, guard, log, factory)
                        finished = sum(len(folds) - len(_pending(ckpt, fp, inputs.frame, m, folds)) for m in spec.models) - done_before
                        guard.check_projection(finished, n_units - done_before, time.time() - started)
                    del temporal
                    metrics = [row for model in spec.models for row in finish_model(model, inputs, ckpt, fp, out_dir, guard)]
                    sf.atomic_write(out_dir / "cv_auroc.csv", pd.DataFrame(metrics).to_csv(index=False).encode(), guard)
                    training_done = {"models": list(spec.models), "folds": folds}
                    sf.write_json(ckpt / "train.json", {"fingerprint": fp, "result": training_done}, guard)
                if stage == "train":
                    manifest("train_complete", gate=gate, pilot=pilot)
                    return "train_complete"

                base_pred, committed = load_committed_c1(phase2_dir, spec)
                preds = {BASELINE: base_pred}
                for model in spec.models:
                    preds[model] = pd.read_parquet(out_dir / "predictions" / f"predictions_{model}.parquet").sort_values(["subject_id", "start_s"]).reset_index(drop=True)
                    if not preds[model][sf.KEY_COLUMNS].equals(base_pred[sf.KEY_COLUMNS]):
                        raise SystemExit(f"{model}: windows, labels, eligibility or folds differ from committed C1")
                selections, jobs = {}, []
                for job in selection_jobs(preds, annotations, spec):
                    done = stored(f"selection__{job[0]}.json")
                    if done is None:
                        jobs.append(job)
                    else:
                        selections[job[0]] = done
                for i in range(0, len(jobs), n_jobs):
                    guard.check()
                    for name, rows in Parallel(n_jobs=n_jobs)(delayed(selection_task)(*job) for job in jobs[i:i + n_jobs]):
                        sf.write_json(ckpt / f"selection__{name}.json", {"fingerprint": fp, "result": rows}, guard)
                        selections[name] = rows
                    log(f"selection: {min(i + n_jobs, len(jobs))} of {len(jobs)} pending runs done")
                tables = final_tables(preds, annotations, selections, committed, spec, guard)
                verdict = primary_verdict(tables["matched_fa.csv"], tables["comparison.csv"], spec)
                guard.check_write(sf.FINAL_WRITE_ESTIMATE_BYTES)
                for table_name, table in tables.items():
                    sf.atomic_write(out_dir / table_name, table.to_csv(index=False).encode(), guard)
                sf.write_json(out_dir / "primary_verdict.json", verdict, guard)
                sf.atomic_write(out_dir / "summary.md", summary_text(tables, verdict).encode(), guard)
                manifest("complete", gate=gate, pilot=pilot, verdict=verdict)
                log(f"saved {out_dir}")
                return "complete"
    except sf.ResourceStop as e:
        with contextlib.suppress(sf.ResourceStop):
            log(f"STOPPED: {e}")
            manifest("stopped", stopped_by=str(e))
        return "stopped"
    except GateFailed:
        with contextlib.suppress(sf.ResourceStop):
            manifest("gate_failed")
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--confirm-real-data", action="store_true", help="required: acknowledges this stage was approved")
    parser.add_argument("--stage", choices=STAGES, default="gate")
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--n-jobs", type=int, default=MAX_WORKERS)
    parser.add_argument("--rerun-reason", default=None, help="required when a second output directory is used")
    args = parser.parse_args()
    if not args.confirm_real_data:
        raise SystemExit("refusing to touch real data without --confirm-real-data")
    if OUT_DIR.joinpath("run_manifest.json").exists() and args.out_dir.resolve() != OUT_DIR.resolve() and not args.rerun_reason:
        raise SystemExit("an earlier run exists; a second output directory needs --rerun-reason")
    from threadpoolctl import threadpool_limits
    os.nice(10)
    guard = sf.ResourceGuard(args.out_dir, max_seconds=MAX_SECONDS)
    inputs = load_inputs()
    annotations = load_all_annotations(inputs.frame.subject_id.unique())
    with threadpool_limits(limits=1):
        status = run_stage(args.stage, inputs, annotations, Spec(), args.out_dir, PHASE2_DIR, guard, args.n_jobs, rerun_reason=args.rerun_reason)
    raise SystemExit(0 if status in ("gate_passed", "pilot_complete", "train_complete", "complete") else 3)


if __name__ == "__main__":
    main()
