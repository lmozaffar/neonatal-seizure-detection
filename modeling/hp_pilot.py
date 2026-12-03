"""Phase 3, Stage 1: exploratory C/gamma pilot of the A1 and C1 SVCs.

    .venv/bin/python -m modeling.hp_pilot --reproduce              # gate: retrain outer fold 1, compare with Phase 2
    .venv/bin/python -m modeling.hp_pilot --train                  # 2 arms x 5 configs x 4 inner folds = 40 fits
    .venv/bin/python -m modeling.hp_pilot --evaluate               # event-level scoring of the saved inner scores

EXPLORATORY: model fitting is strictly patient-separated, but threshold and
postprocessing selection is not fully nested. An inner fold's threshold is chosen
on the other inner folds' scores, and those came from models trained on that inner
fold's patients. Candidate thresholds are also quantiles over all inner folds. The
results compare configurations; they are not performance estimates.

Patient separation
  * Fold 0 is removed right after loading, before channel labels are built or any
    model code runs. --reproduce is the one exception: it retrains an existing
    Phase 2 fold, so it needs the same training patients, and it reports only
    whether the scores match.
  * Each inner fold (1-4) trains on the other three; score_fold asserts that training
    and scored patients are disjoint. Imputation, scaling and the gamma value are
    fitted inside the pipeline, on that fit's training rows only.

Gamma. `multiplier == 1` is sklearn's own gamma="scale". Any other multiplier is
that multiplier x the value sklearn's "scale" would give: 1 / (n_features * X.var())
of the imputed, scaled training matrix the SVC receives (ScaledGammaSVC).

Reads the processed feature files, the annotation files, results/folds.csv and the
saved Phase 2 predictions. Opens no EEG file and writes only inside
results/hp_pilot/. --train refuses to start until --reproduce has passed for the
arms requested.

Stopping and resuming. A background thread samples free disk and swap every 5 s
and stops the run below 1.5 GB free, above 6 GB swap, after 3 h in total (summed
across restarts), or when a batch exceeds its limit. A stop kills the workers and
exits with status 3. The unit of work is (arm, config, inner fold), saved
atomically with its marker written last, so a rerun skips finished units.
run_manifest.json records the inputs and settings and blocks a resume if they change.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import signal
import subprocess
import threading
import time
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from joblib import Parallel, delayed, parallel_config
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.svm import SVC

from helsinki.paths import ANNOTATIONS_DIR
from modeling.common import FOLDS_CSV, RESULTS_DIR, add_folds, training_mask
from modeling.dual_threshold import N_BOOT, SEED, SHORT_S, paired_bootstrap
from modeling.events import FA_TARGETS, load_all_annotations, postprocess_grid
from modeling.models import SVC_MAX_NEGATIVES, NegativeSubsampler, _pipeline
from modeling.phase1_froc import load_assignments, run_model
from modeling.phase1_summary import md_table
from modeling.phase2_evaluate import MAX_REALISED_FA, METHOD, PROTOCOL_LIST, arm_tables
from modeling.phase2_features import (A0_TOLERANCE, AGGREGATED, FEATURE_SET_NAME, MAX_POSITIVE_ROWS, PROCESSED_DIR,
                                      channel_labels, fit_predict_aggregated, fit_predict_channels,
                                      load_channel_annotations, load_inputs, max_over_valid)
from modeling.protocols import MAJORITY
from modeling.run_experiments import PREDICTION_COLUMNS

OUT_DIR = RESULTS_DIR / "hp_pilot"
PHASE2_PREDICTIONS = RESULTS_DIR / "phase2" / "predictions"
EXPLORATORY_NOTICE = ("EXPLORATORY SCREENING, NOT A PERFORMANCE ESTIMATE: threshold and postprocessing selection is "
                      "not fully nested, so these results only compare configurations.")
ANALYSIS_LABEL = "exploratory_not_nested"
PILOT_FEATURE_SET = "hp_pilot"

ARMS = ("A1", "C1")
RESERVED_FOLD = 0
DEV_FOLDS = (1, 2, 3, 4)
REPRODUCTION_FOLD = 1
MAX_WORKERS = 4
PATIENT_16 = 16
PRIMARY_TARGET = 1.0
MIN_OVERALL_GAIN = 0.03
MIN_SHORT_GAIN = 0.05
MAX_OVERALL_LOSS = 0.01
MIN_FOLDS_NOT_WORSE = 3
GUARD_EXIT_CODE = 3
TEMP_DIR = "_joblib_tmp"
BATCH_LIMIT_S = {"A1": 600.0, "C1": 1500.0}
PROCESSED_FILES = ("feature_table.parquet", "spike_window_features.parquet", "channel_index.parquet",
                   "channel_features.npy", "spike_channel_features.npy", "channel_valid.npy")


@dataclass(frozen=True)
class SvcConfig:
    name: str
    C: float
    gamma_multiplier: float


DEFAULT_CONFIG = SvcConfig("c1p0_gscale", 1.0, 1.0)
CONFIGS = (DEFAULT_CONFIG,
           SvcConfig("c0p3_gscale", 0.3, 1.0),
           SvcConfig("c3p0_gscale", 3.0, 1.0),
           SvcConfig("c1p0_g0p3", 1.0, 0.3),
           SvcConfig("c3p0_g0p3", 3.0, 0.3))


class ScaledGammaSVC(ClassifierMixin, BaseEstimator):
    """RBF SVC with gamma = gamma_multiplier x sklearn's "scale" value of the X given to fit."""

    def __init__(self, C: float = 1.0, gamma_multiplier: float = 0.3, class_weight="balanced"):
        self.C = C
        self.gamma_multiplier = gamma_multiplier
        self.class_weight = class_weight

    def fit(self, X, y):
        X = np.asarray(X, float)
        variance = X.var()
        if not variance > 0:
            raise ValueError("gamma is undefined: the training matrix has zero variance")
        self.scale_gamma_ = 1.0 / (X.shape[1] * variance)
        self.gamma_ = self.gamma_multiplier * self.scale_gamma_
        self.svc_ = SVC(kernel="rbf", C=self.C, gamma=self.gamma_, class_weight=self.class_weight).fit(X, y)
        self.classes_ = self.svc_.classes_
        return self

    def decision_function(self, X):
        return self.svc_.decision_function(np.asarray(X, float))

    def predict(self, X):
        return self.svc_.predict(np.asarray(X, float))


def make_svc(config: SvcConfig) -> NegativeSubsampler:
    """The Phase 2 SVC (negative cap, imputer, scaler, RBF, balanced classes) with this C and gamma."""
    if config.gamma_multiplier == 1.0:
        classifier = SVC(kernel="rbf", C=config.C, gamma="scale", class_weight="balanced")
    else:
        classifier = ScaledGammaSVC(C=config.C, gamma_multiplier=config.gamma_multiplier)
    return NegativeSubsampler(_pipeline(classifier))


def check_out_dir(out_dir: Path, root: Path = OUT_DIR) -> Path:
    """Everything this script writes goes under results/hp_pilot/, leaving every earlier result alone."""
    resolved, root = Path(out_dir).resolve(), Path(root).resolve()
    if resolved != root and root not in resolved.parents:
        raise SystemExit(f"refusing to write to {out_dir}: pilot outputs must be inside {root}")
    return resolved


def _temporary(path: Path) -> Path:
    return path.with_name(f".{path.name}.{os.getpid()}.tmp")


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = _temporary(path)
    temporary.write_text(text)
    os.replace(temporary, path)


def atomic_save_npy(path: Path, array: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = _temporary(path)
    with open(temporary, "wb") as handle:
        np.save(handle, array)
    os.replace(temporary, path)


def atomic_to_parquet(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = _temporary(path)
    frame.to_parquet(temporary, index=False)
    os.replace(temporary, path)


def atomic_to_csv(path: Path, frame: pd.DataFrame) -> None:
    atomic_write_text(path, frame.to_csv(index=False))


def file_signature(path: Path) -> dict:
    stat = Path(path).stat()
    return {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def build_manifest(processed_dir: Path = PROCESSED_DIR, annotations_dir: Path = ANNOTATIONS_DIR,
                   folds_csv: Path = FOLDS_CSV, saved_dir: Path = PHASE2_PREDICTIONS) -> dict:
    """What a resumed run must have in common with the run that wrote the existing units."""
    paths = [Path(processed_dir) / name for name in PROCESSED_FILES]
    paths += sorted(Path(annotations_dir).glob("*.csv")) + sorted(Path(annotations_dir).glob("*.xlsx"))
    paths += [Path(folds_csv)] + [Path(saved_dir) / f"predictions_{arm}_{FEATURE_SET_NAME}.parquet" for arm in ARMS]
    return {"analysis": ANALYSIS_LABEL, "notice": EXPLORATORY_NOTICE, "arms": list(ARMS),
            "configs": [asdict(c) for c in CONFIGS], "reserved_fold": RESERVED_FOLD, "dev_folds": list(DEV_FOLDS),
            "max_positive_rows": MAX_POSITIVE_ROWS, "svc_max_negatives": SVC_MAX_NEGATIVES,
            "sklearn": sklearn.__version__, "inputs": {str(p): file_signature(p) for p in paths}}


def check_or_write_manifest(out_dir: Path, manifest: dict) -> None:
    path = out_dir / "run_manifest.json"
    text = json.dumps(manifest, indent=1, sort_keys=True)
    if path.exists():
        if json.dumps(json.loads(path.read_text()), indent=1, sort_keys=True) != text:
            raise SystemExit(f"{path} does not match the current inputs or settings; refusing to resume")
        return
    atomic_write_text(path, text)


@dataclass(frozen=True)
class GuardLimits:
    start_min_free_gb: float = 5.0
    start_max_swap_gb: float = 2.5
    min_free_gb: float = 1.5
    max_swap_gb: float = 6.0
    max_total_s: float = 3 * 3600.0
    poll_s: float = 5.0


class GuardStopped(Exception):
    """A resource limit prevented the run from starting."""


def parse_swap_used_gb(text: str) -> float:
    """`used` of `sysctl vm.swapusage` output, in GiB."""
    match = re.search(r"used\s*=\s*([0-9.]+)([MG])", text)
    if not match:
        raise ValueError(f"cannot read swap usage from: {text!r}")
    return float(match.group(1)) / (1024.0 if match.group(2) == "M" else 1.0)


def read_swap_used_gb() -> float:
    return parse_swap_used_gb(subprocess.run(["sysctl", "vm.swapusage"], capture_output=True, text=True, check=True).stdout)


def find_modeling_processes(ps_text: str, own_pid: int) -> list[int]:
    """Pids of Python processes running `-m modeling.*`, other than this one.

    Matching on the executable means a shell whose command line mentions the module does not count."""
    found = []
    for line in ps_text.splitlines():
        parts = line.split(None, 1)
        if len(parts) == 2 and parts[0].isdigit() and int(parts[0]) != own_pid and re.match(
                r"\S*python[0-9.]*\s+(.*\s)?-m\s+modeling\.", parts[1], re.IGNORECASE):
            found.append(int(parts[0]))
    return found


def other_modeling_processes() -> list[int]:
    return find_modeling_processes(subprocess.run(["ps", "-axo", "pid=,command="], capture_output=True, text=True,
                                                  check=True).stdout, os.getpid())


def worker_descendants(ps_text: str, root: int) -> list[int]:
    """Descendants of `root` to kill, sparing joblib's resource trackers so they can clean up shared resources."""
    children: dict[int, list[int]] = {}
    commands: dict[int, str] = {}
    for line in ps_text.splitlines():
        parts = line.split(None, 2)
        if len(parts) >= 2 and parts[0].isdigit() and parts[1].isdigit():
            children.setdefault(int(parts[1]), []).append(int(parts[0]))
            commands[int(parts[0])] = parts[2] if len(parts) == 3 else ""
    found, stack = [], list(children.get(root, []))
    while stack:
        pid = stack.pop()
        found.append(pid)
        stack.extend(children.get(pid, []))
    return sorted(pid for pid in found if "resource_tracker" not in commands[pid])


def terminate_run(out_dir: Path) -> None:
    """Kill this process's workers, remove this run's temporary folder and exit with GUARD_EXIT_CODE."""
    ps_text = subprocess.run(["ps", "-axo", "pid=,ppid=,command="], capture_output=True, text=True).stdout
    for pid in worker_descendants(ps_text, os.getpid()):
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    shutil.rmtree(Path(out_dir) / TEMP_DIR, ignore_errors=True)
    os._exit(GUARD_EXIT_CODE)


def prior_elapsed_s(path: Path) -> float:
    """The last complete elapsed_s in resources.csv; a line cut off by a stop is skipped."""
    if not path.exists():
        return 0.0
    for line in reversed(path.read_text().splitlines()[1:]):
        fields = line.split(",")
        if len(fields) == 5:
            try:
                return float(fields[0])
            except ValueError:
                continue
    return 0.0


class ResourceGuard:
    """Refuses to start, or stops a running job, when a limit is crossed. Use as a context manager."""

    def __init__(self, out_dir: Path, limits: GuardLimits = GuardLimits(), free_gb=None, swap_gb=None, others=None,
                 on_stop=None, clock=time.monotonic):
        self.out_dir = Path(out_dir)
        self.limits = limits
        self._free_gb = free_gb or (lambda: shutil.disk_usage(self.out_dir).free / 1024 ** 3)
        self._swap_gb = swap_gb or read_swap_used_gb
        self._others = others or other_modeling_processes
        self._on_stop = on_stop or (lambda: terminate_run(self.out_dir))
        self._clock = clock
        self._resources = self.out_dir / "resources.csv"
        self._base_elapsed = prior_elapsed_s(self._resources)
        self._start = clock()
        self._batch: tuple[str, float, float] | None = None
        self._halt = threading.Event()
        self._thread: threading.Thread | None = None
        self.stop_reason: str | None = None

    def elapsed_s(self) -> float:
        return self._base_elapsed + self._clock() - self._start

    def _write_stopped(self, reason: str) -> None:
        atomic_write_text(self.out_dir / "stopped.json", json.dumps(
            {"reason": reason, "elapsed_s": self.elapsed_s(), "batch": self._batch[0] if self._batch else None}, indent=1))

    def preflight(self) -> None:
        """Raise GuardStopped unless this job may start; a pass clears an earlier stopped.json."""
        limits = self.limits
        problems = []
        try:
            free, swap = self._free_gb(), self._swap_gb()
            others = self._others()
        except Exception as error:      # a limit that cannot be measured is not known to be respected
            problems.append(f"could not read resources: {error}")
        else:
            if free < limits.start_min_free_gb:
                problems.append(f"free disk {free:.2f} GB is below {limits.start_min_free_gb} GB")
            if swap > limits.start_max_swap_gb:
                problems.append(f"swap {swap:.2f} GB is above {limits.start_max_swap_gb} GB")
            if others:
                problems.append(f"other modeling processes are running: {others}")
        if self.elapsed_s() >= limits.max_total_s:
            problems.append(f"the {limits.max_total_s:.0f} s total limit is already used")
        if problems:
            reason = "; ".join(problems)
            self._write_stopped(reason)
            raise GuardStopped(reason)
        (self.out_dir / "stopped.json").unlink(missing_ok=True)

    def set_batch(self, label: str, limit_s: float) -> None:
        self._batch = (label, self._clock(), limit_s)

    def clear_batch(self) -> None:
        self._batch = None

    def poll_once(self) -> str | None:
        """Sample resources, log them, and return the reason to stop if a limit is crossed."""
        limits = self.limits
        batch = self._batch
        elapsed = self.elapsed_s()
        batch_s = self._clock() - batch[1] if batch else 0.0
        try:
            free, swap = self._free_gb(), self._swap_gb()
        except Exception as error:
            return f"could not read resources: {error}"
        if not self._resources.exists():
            self._resources.write_text("elapsed_s,free_gb,swap_gb,batch,batch_s\n")
        with open(self._resources, "a") as handle:
            handle.write(f"{elapsed:.1f},{free:.3f},{swap:.3f},{batch[0] if batch else ''},{batch_s:.1f}\n")
        if free < limits.min_free_gb:
            return f"free disk {free:.2f} GB is below {limits.min_free_gb} GB"
        if swap > limits.max_swap_gb:
            return f"swap {swap:.2f} GB is above {limits.max_swap_gb} GB"
        if elapsed > limits.max_total_s:
            return f"total time exceeded {limits.max_total_s:.0f} s"
        if batch and batch_s > batch[2]:
            return f"batch {batch[0]} exceeded {batch[2]:.0f} s"
        return None

    def _watch(self) -> None:
        while True:
            reason = self.poll_once()
            if reason:
                self.stop_reason = reason
                self._write_stopped(reason)
                self._on_stop()
                return
            if self._halt.wait(self.limits.poll_s):
                return

    def __enter__(self) -> "ResourceGuard":
        self._halt.clear()
        self._thread = threading.Thread(target=self._watch, name="resource-guard", daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *_) -> None:
        self._halt.set()
        if self._thread:
            self._thread.join()


@dataclass
class ArmInputs:
    """Row-aligned arrays for one arm. `matrix`: (windows, features) for A1, (windows, 18, features) for C1."""
    arm: str
    subject_id: np.ndarray
    folds: np.ndarray
    trainable: np.ndarray
    eligible: np.ndarray
    matrix: np.ndarray
    labels: np.ndarray
    valid: np.ndarray | None
    development: bool


def restrict_to_development(df: pd.DataFrame, *arrays):
    """(df, *arrays) without the reserved fold; rows stay in order and df gets a fresh index."""
    keep = df.fold.to_numpy() != RESERVED_FOLD
    out = df.loc[keep].reset_index(drop=True)
    if sorted(int(f) for f in out.fold.unique()) != list(DEV_FOLDS):
        raise ValueError(f"development data must hold exactly folds {DEV_FOLDS}")
    return (out, *(np.asarray(a)[keep] for a in arrays))


def check_fold_structure(subject_id: np.ndarray, folds: np.ndarray) -> None:
    per_subject = pd.DataFrame({"subject_id": subject_id, "fold": folds}).groupby("subject_id").fold.nunique()
    if (per_subject != 1).any():
        raise ValueError(f"patients in more than one fold: {per_subject.index[per_subject != 1].tolist()}")


def assert_patient_separated(inputs: ArmInputs, fold: int) -> None:
    train = inputs.trainable & (inputs.folds != fold)
    held = inputs.folds == fold
    if not held.any() or not train.any():
        raise ValueError(f"fold {fold} has no held-out or no training rows")
    shared = np.intersect1d(inputs.subject_id[train], inputs.subject_id[held])
    if shared.size:
        raise AssertionError(f"patients in both training and held-out data of fold {fold}: {shared.tolist()}")
    if inputs.development and (fold == RESERVED_FOLD or (inputs.folds == RESERVED_FOLD).any()):
        raise AssertionError("the reserved fold reached development code")


def load_arm_inputs(arms, processed_dir: Path = PROCESSED_DIR, *, development: bool, folds_table: pd.DataFrame | None = None):
    """(window table without scores, {arm: ArmInputs}). With development=True, fold 0 is gone before anything else."""
    df, channels, spike_channels, valid = load_inputs(processed_dir)
    df = add_folds(df, folds_table)
    if development:
        df, channels, spike_channels, valid = restrict_to_development(df, channels, spike_channels, valid)
    subject_id, folds = df.subject_id.to_numpy(), df.fold.to_numpy()
    check_fold_structure(subject_id, folds)
    shared = dict(subject_id=subject_id, folds=folds, trainable=training_mask(df).to_numpy(),
                  eligible=df.eligible.to_numpy(bool), development=development)
    inputs = {}
    if "A1" in arms:
        inputs["A1"] = ArmInputs("A1", matrix=df[AGGREGATED["A1"]].to_numpy(float), labels=df.label.to_numpy(),
                                 valid=None, **shared)
    if "C1" in arms:
        seizures = load_channel_annotations()[0]
        seizures = seizures[seizures.subject_id.isin(np.unique(subject_id))]
        inputs["C1"] = ArmInputs("C1", matrix=np.concatenate([np.asarray(channels), np.asarray(spike_channels)], axis=2),
                                 labels=channel_labels(df, seizures), valid=valid, **shared)
    return df[[c for c in PREDICTION_COLUMNS if c != "score"]].copy(), inputs


def score_fold(inputs: ArmInputs, fold: int, factory) -> tuple[np.ndarray, float, int]:
    """(window scores of the held-out fold, seconds, training rows offered to the model), using the Phase 2 code."""
    assert_patient_separated(inputs, fold)
    if inputs.arm == "A1":
        _, scores, seconds = fit_predict_aggregated(inputs.matrix, inputs.labels, inputs.folds, inputs.trainable, fold,
                                                    factory=factory)
        return np.asarray(scores, float), seconds, int((inputs.trainable & (inputs.folds != fold)).sum())
    _, channel_scores, seconds, n_rows = fit_predict_channels(inputs.matrix, inputs.labels, inputs.valid, inputs.folds,
                                                              inputs.trainable, inputs.eligible, fold, factory=factory)
    return np.asarray(max_over_valid(channel_scores, np.isfinite(channel_scores)), float), seconds, int(n_rows)


def compare_with_saved(mine: pd.DataFrame, saved: pd.DataFrame, tolerance: float = A0_TOLERANCE) -> dict:
    keys = ["subject_id", "start_s", "end_s", "label", "eligible"]
    mine = mine.sort_values(["subject_id", "start_s"]).reset_index(drop=True)
    saved = saved.sort_values(["subject_id", "start_s"]).reset_index(drop=True)
    same = len(mine) == len(saved) and all((mine[c].to_numpy() == saved[c].to_numpy()).all() for c in keys)
    difference = float(np.abs(mine.score.to_numpy() - saved.score.to_numpy()).max()) if same else float("nan")
    return {"same_windows_labels_eligibility": bool(same), "max_abs_score_diff": difference, "tolerance": tolerance,
            "passed": bool(same and difference <= tolerance)}


def reproduce_arm(inputs: ArmInputs, table: pd.DataFrame, out_dir: Path, saved_dir: Path = PHASE2_PREDICTIONS) -> dict:
    """Retrain REPRODUCTION_FOLD with the default config. Only the comparison is written, never a metric."""
    scores, seconds, _ = score_fold(inputs, REPRODUCTION_FOLD, partial(make_svc, DEFAULT_CONFIG))
    held = table[inputs.folds == REPRODUCTION_FOLD].assign(score=scores)
    saved = pd.read_parquet(saved_dir / f"predictions_{inputs.arm}_{FEATURE_SET_NAME}.parquet")
    result = {"arm": inputs.arm, "fold": REPRODUCTION_FOLD, **compare_with_saved(held, saved[saved.fold == REPRODUCTION_FOLD]),
              "seconds": seconds}
    atomic_write_text(out_dir / "reproduce" / f"{inputs.arm}.json", json.dumps(result, indent=1))
    return result


def require_reproduction(out_dir: Path, arms) -> None:
    for arm in arms:
        path = out_dir / "reproduce" / f"{arm}.json"
        if not (path.exists() and json.loads(path.read_text()).get("passed")):
            raise SystemExit(f"{path} is missing or did not pass; run --reproduce first")


def unit_paths(out_dir: Path, arm: str, config: str, fold: int) -> tuple[Path, Path]:
    folder = out_dir / "scores" / arm / config
    return folder / f"fold{fold}.npy", folder / f"fold{fold}.json"


def save_unit(out_dir: Path, arm: str, config: str, fold: int, scores: np.ndarray, meta: dict) -> None:
    """Scores first, marker last: a unit without its marker does not count as finished."""
    scores_path, meta_path = unit_paths(out_dir, arm, config, fold)
    atomic_save_npy(scores_path, scores)
    atomic_write_text(meta_path, json.dumps({"arm": arm, "config": config, "fold": fold, **meta}, indent=1))


def unit_complete(out_dir: Path, arm: str, config: str, fold: int, expected_rows: int) -> bool:
    scores_path, meta_path = unit_paths(out_dir, arm, config, fold)
    if not (scores_path.exists() and meta_path.exists()):
        return False
    try:
        meta = json.loads(meta_path.read_text())
        scores = np.load(scores_path)
    except (OSError, ValueError, EOFError):
        return False
    return (meta.get("arm"), meta.get("config"), meta.get("fold")) == (arm, config, fold) \
        and scores.shape == (expected_rows,) and bool(np.isfinite(scores).all())


def run_unit(inputs: ArmInputs, config: SvcConfig, fold: int, out_dir: Path) -> None:
    scores, seconds, n_rows = score_fold(inputs, fold, partial(make_svc, config))
    save_unit(out_dir, inputs.arm, config.name, fold, scores,
              {"seconds": seconds, "n_train_rows": n_rows, "n_scores": len(scores)})


def _expected_rows(inputs: ArmInputs, fold: int) -> int:
    return int((inputs.folds == fold).sum())


def run_tasks(tasks: list, n_jobs: int, out_dir: Path) -> None:
    """Parallel with one math-library thread per worker and joblib's temporary files in this run's own folder."""
    temporary = out_dir / TEMP_DIR
    temporary.mkdir(parents=True, exist_ok=True)
    with parallel_config(backend="loky", inner_max_num_threads=1, temp_folder=str(temporary)):
        Parallel(n_jobs=min(n_jobs, MAX_WORKERS))(tasks)
    shutil.rmtree(temporary, ignore_errors=True)


def train(inputs: dict, out_dir: Path, guard: ResourceGuard, n_jobs: int = MAX_WORKERS, configs=CONFIGS, folds=DEV_FOLDS) -> int:
    """Run every unfinished unit, one (arm, config) batch at a time; returns how many units ran."""
    ran = 0
    for arm, arm_inputs in inputs.items():
        for config in configs:
            pending = [f for f in folds if not unit_complete(out_dir, arm, config.name, f, _expected_rows(arm_inputs, f))]
            if not pending:
                continue
            guard.set_batch(f"{arm}/{config.name}", BATCH_LIMIT_S[arm])
            run_tasks([delayed(run_unit)(arm_inputs, config, f, out_dir) for f in pending], n_jobs, out_dir)
            guard.clear_batch()
            ran += len(pending)
            print(f"{arm} {config.name}: inner folds {pending} done", flush=True)
    return ran


def predictions_path(out_dir: Path, arm: str, config: str) -> Path:
    return out_dir / "predictions" / f"predictions_{arm}_{config}.parquet"


def assemble_predictions(table: pd.DataFrame, out_dir: Path, arm: str, config: str, folds=DEV_FOLDS) -> pd.DataFrame:
    """Join an arm/config's inner-fold scores into one table with the Phase 2 prediction columns."""
    parts = []
    for fold in folds:
        held = table[table.fold == fold]
        if not unit_complete(out_dir, arm, config, fold, len(held)):
            raise SystemExit(f"{arm} {config} fold {fold} is not finished")
        parts.append(held.assign(score=np.load(unit_paths(out_dir, arm, config, fold)[0])))
    out = pd.concat(parts).sort_values(["subject_id", "start_s"]).reset_index(drop=True)[PREDICTION_COLUMNS]
    if RESERVED_FOLD in set(out.fold) or out.score.isna().any() or len(out) != len(table[table.fold.isin(folds)]):
        raise AssertionError(f"{arm} {config}: assembled predictions failed validation")
    atomic_to_parquet(predictions_path(out_dir, arm, config), out)
    return out


def model_key(arm: str, config: str) -> str:
    return f"{arm}__{config}"


def sweep_paths(out_dir: Path, key: str) -> tuple[Path, Path]:
    parts = out_dir / "froc" / "parts"
    return parts / f"selected_{key}.csv", parts / f"points_{key}.csv"


def sweep_unit(key: str, predictions: pd.DataFrame, annotations, grid, out_dir: Path) -> None:
    """All postprocessing settings, thresholds, protocols and FA/h targets of one score set; saved so it can resume."""
    selected_path, points_path = sweep_paths(out_dir, key)
    if selected_path.exists() and points_path.exists():
        return
    out = run_model(predictions, annotations, PROTOCOL_LIST, grid, FA_TARGETS)
    identity = {"model": key, "feature_set": PILOT_FEATURE_SET}
    atomic_to_csv(selected_path, pd.DataFrame([{**identity, **r} for r in out["selected"]]))
    atomic_to_csv(points_path, pd.DataFrame([{**identity, **r} for r in out["points"]]))


def without_patient(tables: dict, subject: int = PATIENT_16) -> dict:
    """The table, events and patient rows of an arm_tables() result without one patient (reporting only)."""
    return {name: tables[name][tables[name].subject_id != subject].reset_index(drop=True)
            for name in ("table", "events", "patients")}


def pooled_rates(table: pd.DataFrame) -> dict:
    return {"sensitivity": table.n_detected.sum() / table.n_events.sum(),
            "sensitivity_short": table.n_detected_short.sum() / table.n_events_short.sum(),
            "fa_per_h": table.n_false_alarms_protocol.sum() / table.hours_protocol.sum(),
            "n_events": int(table.n_events.sum()), "n_events_short": int(table.n_events_short.sum())}


def compare_tables(config_tables: dict, default_tables: dict, n_boot: int) -> dict:
    """Pooled rates of a config and its arm's default, and their paired patient-bootstrap intervals."""
    a, r = pooled_rates(config_tables["table"]), pooled_rates(default_tables["table"])
    boot = paired_bootstrap(default_tables["table"], config_tables["table"], default_tables["events"],
                            config_tables["events"], n_boot=n_boot, seed=SEED)
    return {"sensitivity_config": a["sensitivity"], "sensitivity_default": r["sensitivity"],
            "d_sensitivity": a["sensitivity"] - r["sensitivity"],
            "sensitivity_short_config": a["sensitivity_short"], "sensitivity_short_default": r["sensitivity_short"],
            "d_sensitivity_short": a["sensitivity_short"] - r["sensitivity_short"],
            "fa_per_h_config": a["fa_per_h"], "fa_per_h_default": r["fa_per_h"],
            "n_events": a["n_events"], "n_events_short": a["n_events_short"], **boot}


def fold_gains(config_events: pd.DataFrame, default_events: pd.DataFrame, short: bool) -> pd.Series:
    """Per inner fold: the config's sensitivity minus the default's, on all or on short events."""
    def rate(events):
        chosen = events[events.duration_s < SHORT_S] if short else events
        return chosen.groupby("fold").detected.mean()
    return rate(config_events) - rate(default_events)


def gate_decision(all_patients: dict, without_16: dict, overall_gains: pd.Series, short_gains: pd.Series) -> dict:
    """The agreed Stage 1 screen, applied at majority, <= 1 FA/h. It is reported only; nothing acts on it."""
    tolerance = 1e-12
    within_budget = all_patients["fa_per_h_config"] <= MAX_REALISED_FA + tolerance
    overall = (all_patients["d_sensitivity"] >= MIN_OVERALL_GAIN - tolerance
               and int((overall_gains >= 0).sum()) >= MIN_FOLDS_NOT_WORSE)
    short = (all_patients["d_sensitivity_short"] >= MIN_SHORT_GAIN - tolerance
             and all_patients["d_sensitivity"] >= -MAX_OVERALL_LOSS - tolerance
             and int((short_gains >= 0).sum()) >= MIN_FOLDS_NOT_WORSE
             and without_16["d_sensitivity_short"] >= MIN_SHORT_GAIN - tolerance
             and without_16["d_sensitivity"] >= -MAX_OVERALL_LOSS - tolerance)
    return {"gate_within_fa_budget": bool(within_budget), "gate_overall_route": bool(overall),
            "gate_short_route": bool(short), "gate_passed": bool(within_budget and (overall or short))}


def per_fold_rows(tables: dict) -> pd.DataFrame:
    events = tables["events"].assign(short=lambda e: e.duration_s < SHORT_S)
    events["detected_short"] = events.detected & events.short
    counts = events.groupby("fold").agg(n_events=("detected", "size"), n_detected=("detected", "sum"),
                                        n_events_short=("short", "sum"), n_detected_short=("detected_short", "sum"))
    alarms = tables["patients"].groupby("fold")[["n_false_alarms_protocol", "hours_protocol"]].sum()
    out = counts.join(alarms, how="outer").fillna(0)
    return out.assign(sensitivity=out.n_detected / out.n_events, sensitivity_short=out.n_detected_short / out.n_events_short,
                      fa_per_h=out.n_false_alarms_protocol / out.hours_protocol).reset_index()


def evaluate(out_dir: Path, arms=ARMS, configs=CONFIGS, n_jobs: int = MAX_WORKERS, n_boot: int = N_BOOT, grid=None) -> pd.DataFrame:
    """Sweep every score set, then compare each non-default config with its own arm's default."""
    keys = {(arm, c.name): model_key(arm, c.name) for arm in arms for c in configs}
    missing = [p for p in (predictions_path(out_dir, a, c) for a, c in keys) if not p.exists()]
    if missing:
        raise SystemExit(f"run --train first; missing {[str(m) for m in missing]}")
    predictions = {pair: pd.read_parquet(predictions_path(out_dir, *pair)) for pair in keys}
    if any(RESERVED_FOLD in set(p.fold) for p in predictions.values()):
        raise AssertionError("the reserved fold reached the evaluation")
    annotations = load_all_annotations(set(next(iter(predictions.values())).subject_id.unique()))
    grid = postprocess_grid() if grid is None else grid
    run_tasks([delayed(sweep_unit)(key, predictions[pair], annotations, grid, out_dir) for pair, key in keys.items()],
              n_jobs, out_dir)

    froc = out_dir / "froc"
    for index, name in enumerate(("selected.csv", "operating_points.csv")):
        atomic_to_csv(froc / name, pd.concat([pd.read_csv(sweep_paths(out_dir, key)[index]) for key in keys.values()],
                                             ignore_index=True))

    comparisons, patients, folds = [], [], []
    for protocol in PROTOCOL_LIST:
        for target in FA_TARGETS:
            tables = {pair: arm_tables(predictions[pair], annotations, protocol,
                                       load_assignments(froc, key, PILOT_FEATURE_SET, protocol.name, target)[METHOD])
                      for pair, key in keys.items()}
            context = {"analysis": ANALYSIS_LABEL, "protocol": protocol.name, "fa_target": target}
            for (arm, config), t in tables.items():
                reduced = without_patient(t)
                identity = {**context, "arm": arm, "config": config}
                patients.append(t["patients"].assign(**identity))
                folds.append(per_fold_rows(t).assign(patient_set="all", **identity))
                folds.append(per_fold_rows(reduced).assign(patient_set="without_patient_16", **identity))
                if config == DEFAULT_CONFIG.name:
                    continue
                default = tables[(arm, DEFAULT_CONFIG.name)]
                default_reduced = without_patient(default)
                everyone = compare_tables(t, default, n_boot)
                without = compare_tables(reduced, default_reduced, n_boot)
                gate = {"gate_passed": None}
                if protocol.name == MAJORITY.name and np.isclose(target, PRIMARY_TARGET):
                    gate = gate_decision(everyone, without, fold_gains(t["events"], default["events"], False),
                                         fold_gains(t["events"], default["events"], True))
                comparisons.append({**identity, "reference": DEFAULT_CONFIG.name, "patient_set": "all", **everyone, **gate})
                comparisons.append({**identity, "reference": DEFAULT_CONFIG.name, "patient_set": "without_patient_16", **without})

    comparison = pd.DataFrame(comparisons)
    atomic_to_csv(out_dir / "comparison.csv", comparison)
    atomic_to_csv(out_dir / "per_patient.csv", pd.concat(patients, ignore_index=True))
    atomic_to_csv(out_dir / "per_fold.csv", pd.concat(folds, ignore_index=True))
    show = ["arm", "config", "protocol", "fa_target", "patient_set", "sensitivity_config", "sensitivity_default",
            "d_sensitivity_ci_low", "d_sensitivity_ci_high", "sensitivity_short_config", "sensitivity_short_default",
            "d_sensitivity_short_ci_low", "d_sensitivity_short_ci_high", "fa_per_h_config", "fa_per_h_default", "gate_passed"]
    atomic_write_text(out_dir / "summary.md", f"# Phase 3 Stage 1: C/gamma pilot\n\n**{EXPLORATORY_NOTICE}**\n\n"
                      "Each config is compared with its own arm's default on inner folds 1-4. Fold 0 was not used. "
                      "Patient 16 is excluded from reporting only; selected thresholds are unchanged.\n\n"
                      + md_table(comparison[show]) + "\n")
    shutil.rmtree(out_dir / TEMP_DIR, ignore_errors=True)
    return comparison


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    what = parser.add_mutually_exclusive_group(required=True)
    what.add_argument("--reproduce", action="store_true")
    what.add_argument("--train", action="store_true")
    what.add_argument("--evaluate", action="store_true")
    parser.add_argument("--arms", nargs="+", default=list(ARMS), choices=ARMS)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--n-jobs", type=int, default=MAX_WORKERS)
    parser.add_argument("--n-boot", type=int, default=N_BOOT)
    args = parser.parse_args(argv)
    if not 1 <= args.n_jobs <= MAX_WORKERS:
        raise SystemExit(f"--n-jobs must be between 1 and {MAX_WORKERS}")
    out_dir = check_out_dir(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    arms = [arm for arm in ARMS if arm in args.arms]
    check_or_write_manifest(out_dir, build_manifest())
    if args.train:
        require_reproduction(out_dir, arms)

    guard = ResourceGuard(out_dir)
    try:
        guard.preflight()
    except GuardStopped as stopped:
        print(f"not started: {stopped}", flush=True)
        return GUARD_EXIT_CODE

    print(EXPLORATORY_NOTICE, flush=True)
    with guard:
        if args.reproduce:
            table, inputs = load_arm_inputs(arms, development=False)
            results = []
            for arm in arms:
                guard.set_batch(f"reproduce/{arm}", BATCH_LIMIT_S[arm])
                results.append(reproduce_arm(inputs[arm], table, out_dir))
                guard.clear_batch()
            print(json.dumps(results, indent=1), flush=True)
            return 0 if all(r["passed"] for r in results) else 1
        if args.train:
            table, inputs = load_arm_inputs(arms, development=True)
            train(inputs, out_dir, guard, args.n_jobs)
            for arm in arms:
                for config in CONFIGS:
                    assemble_predictions(table, out_dir, arm, config.name)
            print(f"saved {out_dir}", flush=True)
            return 0
        evaluate(out_dir, arms, CONFIGS, args.n_jobs, args.n_boot)
        print(f"saved {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
