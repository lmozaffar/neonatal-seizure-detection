"""Fusion of the committed Phase 2 A1 and C1 predictions, aimed at short seizures (Stage 1).

    .venv/bin/python -m modeling.short_fusion --confirm-real-data --gate-only   # reproduction gate, then stop
    .venv/bin/python -m modeling.short_fusion --confirm-real-data               # gate, then the experiment

Without --confirm-real-data the command refuses to start. Retrains nothing and needs no EEG.

Stage 1 is PATIENT-CROSS-FITTED AND EXPLORATORY, NOT STRICTLY NESTED. The scores of a selection
fold g come from a model trained on every fold other than g, including the held-out fold f, so
f's patients indirectly shaped the scores used to choose f's settings. f's scores and labels are
never used directly. A0, A1 and C1 thresholds of Phases 1-2 have the same property. Strict
nesting needs 10 retrained models per arm (Stage 2) and a separate approval. The hypothesis also
came from a discordance analysis of held-out A1 and C1 results on all five folds, so a positive
result here is internal evidence, not independent confirmation.

Inputs: results/phase2/predictions/predictions_{A1,C1}_phase2.parquet, checked against the frozen
SHA-256 values in INPUT_SHA256, so Phase 3 tuning predictions cannot be used by mistake.

Methods. Scores are SVC margins and are never logit-transformed. All weights are equal.
  F2 (primary)      max-rank: max(pct_A1, pct_C1), each a percentile among the eligible scores of
                    the normalisation folds. One threshold, no fitted weights.
  F1 (secondary)    calibrated mean: mean of Platt-calibrated probabilities (fit on the raw margin
                    with windows labelled 0/1 of the normalisation folds).
  F3 (exploratory)  two-gate event OR: flagged seconds of A1 or C1, each with its own Phase 2
                    postprocessing, with a threshold pair chosen on the selection folds. It can
                    never support a success claim.
F1 and F3 cannot replace F2, however they perform.

Patient separation, for held-out fold f:
  normalise a selection fold g   on the three folds other than f and g (never f, never g)
  normalise held-out fold f      on the four selection folds (never f)
  choose postprocessing and      modeling.phase1_froc.choose on the four selection folds, with the
  threshold                      Phase 2 grid; the threshold grid comes from selection folds only
  apply and score                fold f once; fused frames take fold f's rows from outer run f
A1 and C1 keep their committed Phase 2 selections, whose threshold grid pooled all folds.

F3 details. The grid is TWO_GATE_QUANTILES (50 tail levels, top 30% to 0.01%) of each arm's
selection-fold scores at its smoothing. As in modeling.events.scan_down, a pair is feasible only if
it and every stricter pair stay within the FA/h target, which keeps the choice out of the region
where one long detection covers hours. Chosen: highest selection sensitivity, then lower FA/h, then
higher thresholds. Union runs use the smaller of the arms' merge gaps, which cannot understate
false alarms relative to either arm. Alarm times stay causal (modeling.dual_threshold.known_times).

Primary success rule (F2 vs C1, majority, postprocessed, <= 1 FA/h target), all required:
Delta short (< 60 s) sensitivity 95% CI above 0; realised FA/h <= 1.10; lower 95% bound of Delta
overall sensitivity >= -2 points. Simultaneous 98.33% intervals (Bonferroni over three methods) are
reported as well. Analyses that exclude patients are post hoc and labelled so.

Exact FA/h matching (matched_fa.csv) is descriptive: each fold's postprocessing is kept and its
threshold moved by the same number of grid steps, and sensitivity is interpolated on log FA/h at
0.75, at 1.0 and at the lowest realised FA/h among the methods, inside every bootstrap resample.

Reproduction gate. Before any fusion result exists, A1 and C1 go through this harness. Their
choices must equal results/phase2/froc/selected.csv and their metrics results/phase2/comparison.csv.
Otherwise the run stops.

Safeguards: starts only with >= 3 GiB free, stops below 2 GiB, and refuses any write that would
leave less than 1.5 GiB. Stops above 6 GiB of swap, after MAX_SECONDS or when the projection exceeds
it, and whenever another modeling.* process is active. Runs niced, single-threaded BLAS, at most
3 workers. Checkpoints per task allow a stopped run to resume; final tables are written only after
a complete run; nothing is ever deleted.

Outputs in --out-dir (default results/short_fusion/): reproduction_check.csv, selected.csv,
comparison.csv, duration_bins.csv, matched_fa.csv, per_patient.csv, per_fold.csv,
patient_influence.csv, summary.md, run_manifest.json, run.log, checkpoints/.
"""

from __future__ import annotations

import _thread
import argparse
import contextlib
import dataclasses
import hashlib
import json
import os
import re
import shutil
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

from modeling.common import RESULTS_DIR
from modeling.dual_threshold import N_BOOT, SEED, SHORT_S, combined_timeline, patient_table, smoothed_known
from modeling.ensemble import KEY_COLUMNS, align, fixed_counts
from modeling.error_analysis import DURATION_LABELS, duration_bin
from modeling.events import (FA_TARGETS, QUANTILES, PostProcessing, Timeline, events_present, load_all_annotations,
                             match, postprocess_grid)
from modeling.phase1_froc import (choose, evaluate_protocol_assignment, load_assignments, protocol_fold_curves,
                                  protocol_timelines, run_model)
from modeling.phase1_patients import patient_rows
from modeling.phase1_summary import md_table
from modeling.phase2_evaluate import (MAX_REALISED_FA, METHOD, PRIMARY_TARGET, PROTOCOL_LIST, arm_tables,
                                      comparison_row, event_rows)
from modeling.phase2_features import FEATURE_SET_NAME
from modeling.protocols import MAJORITY, PROTOCOL_COUNT_COLUMNS, PROTOCOLS, Protocol

STAGE_1_LABEL = ("Stage 1: patient-cross-fitted and exploratory, NOT strictly nested "
                 "(selection-fold scores come from models that saw the held-out fold)")

PHASE2_DIR = RESULTS_DIR / "phase2"
OUT_DIR = RESULTS_DIR / "short_fusion"
ARMS = ("A1", "C1")
INPUT_SHA256 = {"A1": "1097ab6dc39dc7f68fe2f1a8ff125ef8fdc1dac7eb4895c777766400f82b2ac3",
                "C1": "53abf59729353a2987a81e282f0fb9d5e403d3f099b5ad3985f95b7657b5e9d1"}

METHODS = {"F2": "primary", "F1": "secondary", "F3": "exploratory"}
PRIMARY_METHOD = "F2"
PRIMARY_REFERENCE = "C1"
REFERENCES = ("C1", "A1")
SCORED_METHODS = ("F2", "F1")          # one fused score per window; F3 has none
MIN_D_OVERALL = -0.02
SIMULTANEOUS_LEVEL = 1 - 0.05 / len(METHODS)
TWO_GATE_QUANTILES = 1 - np.geomspace(0.3, 1e-4, 50)
MATCH_STEPS = tuple(range(-20, 21))    # positive: a higher threshold
MATCH_POINTS = (0.75, 1.0)             # plus the lowest realised FA/h among the methods
EXCLUDED_PATIENT = 16                  # noticed in held-out results, so every exclusion is post hoc
TOP_K_SHORT = 5

ALL_PATIENTS = "all_patients"
EXCLUDE_EVAL = "exclude_patient_eval_only"
EXCLUDE_TOP = "exclude_top_short_burden_eval_only"
EXCLUDE_SELECTION = "exclude_patient_from_selection"

GIB = 1024 ** 3
MIN_FREE_BYTES = int(1.5 * GIB)        # no write may leave less than this
STOP_FREE_BYTES = 2 * GIB              # margin above the floor: swap can consume disk quickly
START_FREE_BYTES = 3 * GIB
MAX_SWAP_BYTES = 6 * GIB
MAX_SECONDS = 3 * 3600
MAX_WORKERS = 3
FINAL_WRITE_ESTIMATE_BYTES = 64 * 1024 ** 2
WATCH_INTERVAL_S = 15.0
OTHER_JOB = re.compile(r"(-m\s+modeling\.|build_phase2_features|run_experiments|run_convlstm)")


@dataclass(frozen=True)
class Spec:
    """Everything frozen before evaluation; part of each checkpoint's fingerprint."""
    configs: tuple = tuple(postprocess_grid())
    protocols: tuple = tuple(p.name for p in PROTOCOL_LIST)
    fa_targets: tuple = tuple(FA_TARGETS)
    two_gate_quantiles: tuple = tuple(TWO_GATE_QUANTILES.tolist())
    steps: tuple = MATCH_STEPS
    n_boot: int = N_BOOT
    seed: int = SEED
    excluded_patient: int = EXCLUDED_PATIENT
    top_k_short: int = TOP_K_SHORT

    def as_dict(self) -> dict:
        d = dataclasses.asdict(self)
        d["configs"] = [dataclasses.astuple(c) for c in self.configs]
        return d


def as_config(values) -> PostProcessing:
    return PostProcessing(*(int(v) for v in values))


def config_list(cfg: PostProcessing) -> list:
    return [cfg.smooth, cfg.min_duration_s, cfg.merge_gap_s]


# ---- resources ----------------------------------------------------------------------

class ResourceStop(Exception):
    """A safeguard stopped the run; completed checkpoints stay valid for a later resume."""


def other_modeling_processes() -> list[str]:
    """Commands of modeling jobs other than this process and its ancestors."""
    out = subprocess.run(["ps", "-axo", "pid=,ppid=,command="], capture_output=True, text=True, check=True).stdout
    rows = [line.split(None, 2) for line in out.splitlines() if len(line.split(None, 2)) == 3]
    parent = {int(p): int(pp) for p, pp, _ in rows}
    own, pid = set(), os.getpid()
    while pid and pid not in own:
        own.add(pid)
        pid = parent.get(pid, 0)
    return [cmd for p, _, cmd in rows if int(p) not in own and OTHER_JOB.search(cmd)]


def swap_used_bytes() -> int:
    out = subprocess.run(["sysctl", "vm.swapusage"], capture_output=True, text=True, check=True).stdout
    found = re.search(r"used\s*=\s*([\d.]+)([MG])", out)
    if not found:
        raise ResourceStop(f"cannot read swap use from {out!r}")
    return int(float(found[1]) * (GIB if found[2] == "G" else 1024 ** 2))


@dataclass
class ResourceGuard:
    path: Path
    max_seconds: float = MAX_SECONDS
    started: float = dataclasses.field(default_factory=time.time)

    def free_bytes(self) -> int:
        path = Path(self.path)
        while not path.exists():
            path = path.parent
        return shutil.disk_usage(path).free

    def swap_bytes(self) -> int:
        return swap_used_bytes()

    def other_jobs(self) -> list[str]:
        return other_modeling_processes()

    def check_write(self, n_bytes: int) -> None:
        free = self.free_bytes()
        if free - n_bytes < MIN_FREE_BYTES:
            raise ResourceStop(f"write of {n_bytes} bytes would leave {free - n_bytes} bytes free (floor {MIN_FREE_BYTES})")

    def check(self) -> None:
        free = self.free_bytes()
        if free < STOP_FREE_BYTES:
            raise ResourceStop(f"free disk {free / GIB:.2f} GiB is below the stop level {STOP_FREE_BYTES / GIB:.2f} GiB")
        swap = self.swap_bytes()
        if swap > MAX_SWAP_BYTES:
            raise ResourceStop(f"swap use {swap / GIB:.2f} GiB is above {MAX_SWAP_BYTES / GIB:.2f} GiB")
        if time.time() - self.started > self.max_seconds:
            raise ResourceStop(f"run time exceeded {self.max_seconds / 3600:g} h")
        others = self.other_jobs()
        if others:
            raise ResourceStop(f"another modeling job is active: {others[0][:160]}")

    def check_start(self) -> None:
        free = self.free_bytes()
        if free < START_FREE_BYTES:
            raise ResourceStop(f"free disk {free / GIB:.2f} GiB is below the start level {START_FREE_BYTES / GIB:.2f} GiB")
        self.check()

    def check_projection(self, n_done: int, n_total: int, elapsed: float) -> None:
        """Stops when the mean time per finished task projects past the time budget."""
        projected = time.time() - self.started + elapsed / max(n_done, 1) * (n_total - n_done)
        if n_done and projected > self.max_seconds:
            raise ResourceStop(f"projected run time {projected / 3600:.2f} h exceeds {self.max_seconds / 3600:g} h")

    @contextlib.contextmanager
    def watching(self, interval: float = WATCH_INTERVAL_S):
        """Inside the block a watchdog thread runs check(); a breach stops the workers and the main thread."""
        reason: list[str] = []
        done = threading.Event()

        def watch() -> None:
            while not done.wait(interval):
                try:
                    self.check()
                except ResourceStop as e:
                    reason.append(str(e))
                    with contextlib.suppress(Exception):
                        from joblib.externals.loky import get_reusable_executor
                        get_reusable_executor().shutdown(wait=False, kill_workers=True)
                    _thread.interrupt_main()
                    return

        thread = threading.Thread(target=watch, daemon=True)
        thread.start()
        try:
            yield
        except BaseException as e:             # killed workers surface as various joblib errors
            if reason and not isinstance(e, ResourceStop):
                raise ResourceStop(reason[0]) from e
            raise
        finally:
            done.set()
            thread.join(timeout=interval + 1)


def atomic_write(path: Path, data: bytes, guard: ResourceGuard) -> None:
    """Write through a temporary file in the same directory; the target appears only when complete."""
    guard.check_write(len(data))
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def write_json(path: Path, value, guard: ResourceGuard) -> None:
    atomic_write(path, json.dumps(value, indent=1, sort_keys=True).encode(), guard)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check_out_dir(out_dir: Path) -> None:
    """Inside results/, only results/short_fusion* may be written."""
    out = Path(out_dir).resolve()
    root = RESULTS_DIR.resolve()
    if out == root or (root in out.parents and not out.relative_to(root).parts[0].startswith("short_fusion")):
        raise SystemExit(f"refusing to write to {out}: only results/short_fusion* is allowed inside results/")


# ---- loading ------------------------------------------------------------------------

def load_inputs(phase2_dir: Path = PHASE2_DIR, expected: dict | None = INPUT_SHA256) -> tuple[pd.DataFrame, dict]:
    """(KEY_COLUMNS plus one margin column per arm, file hashes), refusing any file with another hash."""
    hashes, aligned = {}, None
    for arm in ARMS:
        path = Path(phase2_dir) / "predictions" / f"predictions_{arm}_{FEATURE_SET_NAME}.parquet"
        hashes[arm] = sha256_file(path)
        if expected is not None and hashes[arm] != expected[arm]:
            raise SystemExit(f"{path} has SHA-256 {hashes[arm]}, not the committed Phase 2 file {expected[arm]}")
        aligned = align(aligned, pd.read_parquet(path), arm)
    validate_inputs(aligned)
    return aligned, hashes


def validate_inputs(df: pd.DataFrame) -> None:
    eligible = df.eligible.to_numpy(bool)
    for arm in ARMS:
        if not np.isfinite(df[arm].to_numpy(float)[eligible]).all():
            raise ValueError(f"{arm}: non-finite scores on eligible windows")
    if (df.groupby("subject_id").fold.nunique() != 1).any():
        raise ValueError("a patient is in more than one fold")


def margin_frame(df: pd.DataFrame, arm: str) -> pd.DataFrame:
    return df[KEY_COLUMNS].assign(score=df[arm].to_numpy(float))


# ---- normalisation and fusion -------------------------------------------------------

def fit_normalizers(df: pd.DataFrame, fit_mask, arms=ARMS) -> dict:
    """Per arm, from the rows in fit_mask only: sorted eligible margins and Platt (a, b) on the raw margin."""
    fit_mask = np.asarray(fit_mask, bool)
    eligible = df.eligible.to_numpy(bool)
    label = df.label.to_numpy()
    train = fit_mask & eligible & np.isin(label, [0, 1])
    out = {}
    for arm in arms:
        x = df[arm].to_numpy(float)
        platt = LogisticRegression(C=1e6, max_iter=1000).fit(x[train, None], label[train])
        out[arm] = {"reference": np.sort(x[fit_mask & eligible]), "a": float(platt.coef_[0, 0]),
                    "b": float(platt.intercept_[0])}
    return out


def percentile(normalizer: dict, x: np.ndarray) -> np.ndarray:
    """Share of the reference scores at or below each value; NaN stays NaN."""
    ref = normalizer["reference"]
    out = np.searchsorted(ref, x, side="right") / len(ref)
    return np.where(np.isfinite(x), out, np.nan)


def calibrated(normalizer: dict, margin: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-(normalizer["a"] * margin + normalizer["b"])))


def fuse(df: pd.DataFrame, normalizers: dict, method: str, arms=ARMS) -> np.ndarray:
    margins = [df[arm].to_numpy(float) for arm in arms]
    if method == "F2":
        return np.max([percentile(normalizers[a], m) for a, m in zip(arms, margins)], axis=0)
    if method == "F1":
        return np.mean([calibrated(normalizers[a], m) for a, m in zip(arms, margins)], axis=0)
    raise ValueError(f"{method} has no window-level fused score")


def nested_scores(df: pd.DataFrame, method: str, outer_fold: int) -> np.ndarray:
    """Scores of every row when outer_fold is held out: fold g normalised on folds that are neither outer_fold nor g."""
    fold = df.fold.to_numpy()
    scores = np.full(len(df), np.nan)
    for g in np.unique(fold):
        rows = fold == g
        scores[rows] = fuse(df[rows], fit_normalizers(df, ~np.isin(fold, [outer_fold, g])), method)
    return scores


def held_out_frame(df: pd.DataFrame, method: str) -> pd.DataFrame:
    """Composite frame: each fold's rows come from its own outer run."""
    fold = df.fold.to_numpy()
    scores = np.full(len(df), np.nan)
    for f in np.unique(fold):
        rows = fold == f
        scores[rows] = fuse(df[rows], fit_normalizers(df, fold != f), method)
    return df[KEY_COLUMNS].assign(score=scores)


# ---- selection on the selection folds -----------------------------------------------

def with_held_out_placeholder(fold_curves: pd.DataFrame, outer_fold: int) -> pd.DataFrame:
    """Add zero-count rows for the held-out fold, so phase1_froc.choose picks assignment[outer_fold] from
    exactly the four selection folds without ever seeing the held-out fold's data."""
    placeholder = fold_curves[fold_curves.fold == fold_curves.fold.min()].copy()
    placeholder["fold"] = outer_fold
    placeholder[PROTOCOL_COUNT_COLUMNS] = 0
    return pd.concat([fold_curves, placeholder], ignore_index=True)


def select_scored(pred: pd.DataFrame, annotations: dict, protocol: Protocol, outer_fold: int, configs,
                  fa_targets) -> dict:
    """{target: choice} for held-out outer_fold, from selection-fold scores, counts and thresholds only."""
    timelines, events = protocol_timelines(pred, annotations, protocol, {c.smooth for c in configs})
    selection = {k: tl.subset(tl.fold != outer_fold) for k, tl in timelines.items()}
    curves = with_held_out_placeholder(protocol_fold_curves(selection, events, configs), outer_fold)
    out = {}
    for target in fa_targets:
        assignments, rows = choose(curves, list(configs), protocol, target)
        cfg, threshold = assignments[METHOD][outer_fold]
        row = next(r for r in rows if r["method"] == METHOD and r["fold"] == outer_fold)
        grid = curves[(curves.smooth == cfg.smooth) & (curves.min_duration_s == cfg.min_duration_s)
                      & (curves.merge_gap_s == cfg.merge_gap_s)].threshold.unique()
        out[str(target)] = {"config": config_list(cfg), "threshold": threshold, "other_sensitivity": row["other_sensitivity"],
                            "other_fa_per_h": row["other_fa_per_h"], "grid": np.sort(grid).tolist()}
    return out


def select_reference(pred: pd.DataFrame, annotations: dict, protocol: Protocol, configs, fa_targets) -> dict:
    """{target: {fold: choice}} with the Phase 2 selection (threshold grid pooled over folds), for one arm."""
    timelines, events = protocol_timelines(pred, annotations, protocol, {c.smooth for c in configs})
    curves = protocol_fold_curves(timelines, events, configs)
    out = {}
    for target in fa_targets:
        assignments, _ = choose(curves, list(configs), protocol, target)
        out[str(target)] = {str(f): {"config": config_list(cfg), "threshold": t}
                            for f, (cfg, t) in assignments[METHOD].items()}
    return out


# ---- F3: two-gate event OR ----------------------------------------------------------

def check_same_seconds(a: Timeline, b: Timeline) -> None:
    for name in ("subject_id", "second", "evaluable", "event"):
        if not np.array_equal(getattr(a, name), getattr(b, name)):
            raise ValueError(f"the arms' timelines differ in {name}")


def two_gate_match(tl: Timeline, known_a: np.ndarray, known_c: np.ndarray, n_events: int, merge_gap_s: int) -> dict:
    """modeling.events.match() of the union of two arms' known-flagged seconds (`tl`: either arm's timeline)."""
    return match(combined_timeline(tl, np.minimum(known_a, known_c)), 0.5, n_events, 0, merge_gap_s)


def select_two_gate(tl_a: Timeline, tl_c: Timeline, events: pd.DataFrame, cfg_a: PostProcessing, cfg_c: PostProcessing,
                    protocol: Protocol, fa_target: float, quantiles) -> dict:
    """Threshold pair on selection-fold timelines (module doc). Margins are thresholded as they are."""
    check_same_seconds(tl_a, tl_c)
    grid_a = np.unique(np.quantile(tl_a.score[tl_a.evaluable], quantiles))[::-1]      # strictest first
    grid_c = np.unique(np.quantile(tl_c.score[tl_c.evaluable], quantiles))[::-1]
    known_a = [smoothed_known(tl_a, float(t), cfg_a) for t in grid_a]
    known_c = [smoothed_known(tl_c, float(t), cfg_c) for t in grid_c]
    fixed = fixed_counts(tl_a, events)
    hours = (tl_a.evaluable & ~tl_a.ambiguous).sum() / 3600 if protocol.hours_agreed else fixed["hours"]
    gap = min(cfg_a.merge_gap_s, cfg_c.merge_gap_s)
    ok = np.zeros((len(grid_a), len(grid_c)), bool)
    best, n_evaluated = None, 0
    for i in range(len(grid_a)):
        for j in range(len(grid_c)):
            if (i and not ok[i - 1, j]) or (j and not ok[i, j - 1]):
                continue
            m = two_gate_match(tl_a, known_a[i], known_c[j], len(events), gap)
            n_evaluated += 1
            fa = m["det_n_events"] == 0
            n_fa = int((fa & ~m["det_ambiguous"]).sum()) if protocol.fa_lenient else int(fa.sum())
            fa_per_h = n_fa / hours if hours else np.inf
            if fa_per_h > fa_target:
                continue
            ok[i, j] = True
            sensitivity = float((m["event_detected"] & fixed["evaluable_event"]).sum() / max(fixed["n_events"], 1))
            key = (-sensitivity, fa_per_h, i, j)        # i, j ascending: higher thresholds first
            if best is None or key < best[0]:
                best = (key, i, j, sensitivity, fa_per_h)
    out = {"config_a": config_list(cfg_a), "config_c": config_list(cfg_c), "merge_gap_s": gap, "feasible": best is not None,
           "n_evaluated": n_evaluated, "grid_a": np.sort(grid_a).tolist(), "grid_c": np.sort(grid_c).tolist()}
    if best is None:
        return {**out, "threshold_a": np.inf, "threshold_c": np.inf, "other_sensitivity": 0.0, "other_fa_per_h": 0.0}
    _, i, j, sensitivity, fa_per_h = best
    return {**out, "threshold_a": float(grid_a[i]), "threshold_c": float(grid_c[j]), "other_sensitivity": sensitivity,
            "other_fa_per_h": fa_per_h}


def two_gate_timelines(df: pd.DataFrame, annotations: dict, protocol: Protocol, smooth_a, smooth_c):
    a, events = protocol_timelines(margin_frame(df, "A1"), annotations, protocol, set(smooth_a))
    c, _ = protocol_timelines(margin_frame(df, "C1"), annotations, protocol, set(smooth_c))
    return a, c, events


def select_two_gate_fold(df: pd.DataFrame, annotations: dict, protocol: Protocol, target: float, outer_fold: int,
                         cfg_a: PostProcessing, cfg_c: PostProcessing, quantiles) -> dict:
    a, c, events = two_gate_timelines(df, annotations, protocol, {cfg_a.smooth}, {cfg_c.smooth})
    keep = a[cfg_a.smooth].fold != outer_fold
    return select_two_gate(a[cfg_a.smooth].subset(keep), c[cfg_c.smooth].subset(keep), events, cfg_a, cfg_c, protocol,
                           target, np.asarray(quantiles))


def two_gate_composite(a: dict, c: dict, picks: dict) -> tuple[dict, dict]:
    """({1: Timeline}, assignment), so the F3 detections go through the shared evaluation code."""
    base = next(iter(a.values()))
    known = np.full(len(base.score), np.inf)
    assignment = {}
    for fold, p in picks.items():
        cfg_a, cfg_c = as_config(p["config_a"]), as_config(p["config_c"])
        mask = base.fold == fold
        known[mask] = np.minimum(smoothed_known(a[cfg_a.smooth].subset(mask), p["threshold_a"], cfg_a),
                                 smoothed_known(c[cfg_c.smooth].subset(mask), p["threshold_c"], cfg_c))
        assignment[fold] = (PostProcessing(1, 0, int(p["merge_gap_s"])), 0.5)
    return {1: combined_timeline(base, known)}, assignment


def timeline_tables(timelines: dict, events: pd.DataFrame, assignment: dict, protocol: Protocol) -> dict:
    """modeling.phase2_evaluate.arm_tables() for already-built timelines."""
    patients = patient_rows(timelines, events, assignment, protocol)
    ev = event_rows(timelines, events, assignment)
    pooled = evaluate_protocol_assignment(timelines, events, assignment, protocol)
    table = patient_table(ev, patients[["subject_id", "n_false_alarms_protocol", "hours_protocol"]])
    return {"pooled": pooled, "table": table, "events": ev, "patients": patients}


# ---- reproduction gate --------------------------------------------------------------

GATE_SELECTION_NUMERIC = ["smooth", "min_duration_s", "merge_gap_s", "threshold", "other_sensitivity", "other_fa_per_h"]
GATE_METRICS = ["sensitivity_arm", "sensitivity_short_arm", "fa_per_h_arm", "latency_median_arm_s",
                "seizure_patients_none_detected_arm"]
GATE_TOLERANCE = 1e-12


def _same_value(actual, expected) -> bool:
    a, e = float(actual), float(expected)
    return (np.isnan(a) and np.isnan(e)) or abs(a - e) <= GATE_TOLERANCE * max(1.0, abs(e)) or a == e


def _gate_arm(arm: str, df: pd.DataFrame, annotations: dict, configs, protocols, fa_targets):
    pred = margin_frame(df, arm)
    return arm, run_model(pred, annotations, protocols, list(configs), fa_targets)["selected"]


def reproduction_gate(df: pd.DataFrame, annotations: dict, spec: Spec, phase2_dir: Path, n_jobs: int = 2) -> pd.DataFrame:
    """One row per compared value. A1 and C1 are selected again and scored; every value must equal Phase 2."""
    selected = pd.read_csv(Path(phase2_dir) / "froc" / "selected.csv")
    committed_metrics = pd.read_csv(Path(phase2_dir) / "comparison.csv")
    protocols = [PROTOCOLS[p] for p in sorted(spec.protocols, key=lambda p: p != "majority")]
    swept = Parallel(n_jobs=n_jobs)(delayed(_gate_arm)(arm, df, annotations, spec.configs, protocols, spec.fa_targets)
                                    for arm in ARMS)
    rows = []

    def add(kind, arm, protocol, target, method, fold, field, actual, expected, passed):
        rows.append({"kind": kind, "arm": arm, "protocol": protocol, "fa_target": target, "method": method, "fold": fold,
                     "field": field, "actual": actual, "expected": expected, "passed": bool(passed)})

    for arm, new_rows in swept:
        new = pd.DataFrame(new_rows)
        old = selected[(selected.model == arm) & selected.protocol.isin(spec.protocols)
                       & selected.fa_target.isin(spec.fa_targets)]
        merged = new.merge(old, on=["protocol", "fa_target", "method", "fold"], how="outer", suffixes=("", "_phase2"),
                           indicator="merge_state")
        for r in merged.itertuples():
            base = (arm, r.protocol, r.fa_target, r.method, r.fold)
            if r.merge_state != "both":
                add("selection", *base, "row_present", r.merge_state, "both", False)
                continue
            add("selection", *base, "config", r.config, r.config_phase2, r.config == r.config_phase2)
            for c in GATE_SELECTION_NUMERIC:
                actual, expected = getattr(r, c), getattr(r, f"{c}_phase2")
                add("selection", *base, c, actual, expected, _same_value(actual, expected))
        by_target = {(r["protocol"], r["fa_target"], r["fold"]): (PostProcessing(int(r["smooth"]), int(r["min_duration_s"]),
                                                                                 int(r["merge_gap_s"])), float(r["threshold"]))
                     for r in new_rows if r["method"] == METHOD}
        pred = margin_frame(df, arm)
        for protocol in protocols:
            for target in spec.fa_targets:
                assignment = {f: a for (p, t, f), a in by_target.items() if p == protocol.name and t == target}
                tables = arm_tables(pred, annotations, protocol, assignment)
                metric_row = comparison_row(arm, "same", False, protocol.name, target, tables, tables, n_boot=1)
                ref = committed_metrics[(committed_metrics.arm == arm) & (committed_metrics.reference == "A0")
                                        & (committed_metrics.protocol == protocol.name)
                                        & np.isclose(committed_metrics.fa_target, target)]
                base = (arm, protocol.name, target, METHOD, "all")
                if len(ref) != 1:
                    add("metric", *base, "row_present", len(ref), 1, False)
                    continue
                for field in GATE_METRICS:
                    actual, expected = metric_row[field], ref.iloc[0][field]
                    add("metric", *base, field, actual, expected, _same_value(actual, expected))
    return pd.DataFrame(rows)


# ---- bootstrap ----------------------------------------------------------------------

def bootstrap_indices(n_patients: int, n_boot: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, n_patients, size=(n_boot, n_patients))


def bootstrap_deltas(ref_table: pd.DataFrame, arm_table: pd.DataFrame, n_boot: int, seed: int) -> dict[str, np.ndarray]:
    """Bootstrap distributions of arm - reference, with the resamples of dual_threshold.paired_bootstrap."""
    subjects = np.sort(ref_table.subject_id.to_numpy())
    r = ref_table.set_index("subject_id").loc[subjects]
    a = arm_table.set_index("subject_id").loc[subjects]
    idx = bootstrap_indices(len(subjects), n_boot, seed)

    def ratio(t, num, den):
        return t[num].to_numpy(float)[idx].sum(1) / t[den].to_numpy(float)[idx].sum(1)

    with np.errstate(invalid="ignore", divide="ignore"):
        return {"d_sensitivity": ratio(a, "n_detected", "n_events") - ratio(r, "n_detected", "n_events"),
                "d_sensitivity_short": ratio(a, "n_detected_short", "n_events_short")
                - ratio(r, "n_detected_short", "n_events_short"),
                "d_fa_per_h": ratio(a, "n_false_alarms_protocol", "hours_protocol")
                - ratio(r, "n_false_alarms_protocol", "hours_protocol")}


def simultaneous_intervals(ref_table: pd.DataFrame, arm_table: pd.DataFrame, n_boot: int, seed: int,
                           level: float = SIMULTANEOUS_LEVEL) -> dict:
    out = {}
    tail = 100 * (1 - level) / 2
    for name, v in bootstrap_deltas(ref_table, arm_table, n_boot, seed).items():
        lo, hi = np.nanpercentile(v, [tail, 100 - tail])
        out[f"{name}_ci98_low"], out[f"{name}_ci98_high"] = float(lo), float(hi)
    return out


def fusion_success(d_short_ci_low: float, realised_fa: float, d_overall_ci_low: float) -> bool:
    return bool(d_short_ci_low > 0 and realised_fa <= MAX_REALISED_FA and d_overall_ci_low >= MIN_D_OVERALL)


def restrict(t: dict, excluded) -> dict:
    """Tables and pooled metrics of one arm without the excluded patients (nothing is selected again)."""
    excluded = set(int(s) for s in excluded)
    table = t["table"][~t["table"].subject_id.isin(excluded)]
    events = t["events"][~t["events"].subject_id.isin(excluded)]
    patients = t["patients"][~t["patients"].subject_id.isin(excluded)]
    latency = events.latency_s[events.detected]
    pooled = dict(t["pooled"])
    pooled.update(sensitivity=table.n_detected.sum() / table.n_events.sum(),
                  fa_per_h_protocol=table.n_false_alarms_protocol.sum() / table.hours_protocol.sum(),
                  latency_median_s=float(np.median(latency)) if len(latency) else np.nan)
    return {"pooled": pooled, "table": table, "events": events, "patients": patients}


# ---- matching false-alarm rates (descriptive) ---------------------------------------

def step_threshold(grid, threshold: float, step: int) -> float:
    """The threshold `step` grid positions above `threshold` (clamped); the top of the grid is inf: no detections."""
    g = np.r_[np.sort(np.asarray(grid, float)), np.inf]
    i = len(g) - 1 if not np.isfinite(threshold) else int(np.argmin(np.abs(g[:-1] - threshold)))
    return float(g[np.clip(i + step, 0, len(g) - 1)])


@dataclass
class Curve:
    """Per-patient counts per step (rows, strictest threshold first) and per patient."""
    steps: np.ndarray
    detected: np.ndarray
    detected_short: np.ndarray
    false_alarms: np.ndarray
    n_events: np.ndarray
    n_short: np.ndarray
    hours: np.ndarray


def patient_counts(tl: Timeline, events: pd.DataFrame, m: dict, protocol: Protocol, subjects: np.ndarray):
    n = len(subjects)
    ev = np.flatnonzero(events_present(tl, len(events)) & (events.evaluable_s.to_numpy() > 0))
    pos = np.searchsorted(subjects, events.subject_id.to_numpy()[ev])
    short = events.duration_s.to_numpy()[ev] < SHORT_S
    det = m["event_detected"][ev]
    fa = m["det_n_events"] == 0
    if protocol.fa_lenient:
        fa = fa & ~m["det_ambiguous"]
    fa_pos = np.searchsorted(subjects, tl.subject_id[m["det_start"]])[fa]
    in_hours = tl.evaluable & ~tl.ambiguous if protocol.hours_agreed else tl.evaluable
    hour_pos = np.searchsorted(subjects, tl.subject_id[in_hours])
    return {"n_events": np.bincount(pos, minlength=n), "n_short": np.bincount(pos[short], minlength=n),
            "detected": np.bincount(pos[det], minlength=n), "detected_short": np.bincount(pos[det & short], minlength=n),
            "false_alarms": np.bincount(fa_pos, minlength=n), "hours": np.bincount(hour_pos, minlength=n) / 3600}


def build_curve(steps, matches_at, subjects: np.ndarray, protocol: Protocol, events: pd.DataFrame) -> Curve:
    """matches_at(step) yields (fold timeline, match) pairs; steps run from the strictest threshold down."""
    ordered = np.sort(np.asarray(steps, int))[::-1]
    fields = {k: np.zeros((len(ordered), len(subjects))) for k in ("detected", "detected_short", "false_alarms")}
    totals = None
    for s, step in enumerate(ordered):
        parts = [patient_counts(tl, events, m, protocol, subjects) for tl, m in matches_at(int(step))]
        for k in fields:
            fields[k][s] = np.sum([p[k] for p in parts], axis=0)
        totals = {k: np.sum([p[k] for p in parts], axis=0) for k in ("n_events", "n_short", "hours")}
    return Curve(ordered, fields["detected"], fields["detected_short"], fields["false_alarms"], totals["n_events"],
                 totals["n_short"], totals["hours"])


def scored_curve(timelines: dict, events: pd.DataFrame, assignment: dict, grids: dict, protocol: Protocol, steps,
                 subjects: np.ndarray) -> Curve:
    def matches(step):
        for fold, (cfg, threshold) in assignment.items():
            tl = timelines[cfg.smooth].subset(timelines[cfg.smooth].fold == fold)
            t = step_threshold(grids[fold], threshold, step)
            yield tl, match(tl, t, len(events), cfg.min_duration_s, cfg.merge_gap_s)
    return build_curve(steps, matches, subjects, protocol, events)


def two_gate_curve(a: dict, c: dict, events: pd.DataFrame, picks: dict, protocol: Protocol, steps,
                   subjects: np.ndarray) -> Curve:
    def matches(step):
        for fold, p in picks.items():
            cfg_a, cfg_c = as_config(p["config_a"]), as_config(p["config_c"])
            mask = a[cfg_a.smooth].fold == fold
            tl_a, tl_c = a[cfg_a.smooth].subset(mask), c[cfg_c.smooth].subset(mask)
            known_a = smoothed_known(tl_a, step_threshold(p["grid_a"], p["threshold_a"], step), cfg_a)
            known_c = smoothed_known(tl_c, step_threshold(p["grid_c"], p["threshold_c"], step), cfg_c)
            yield tl_a, two_gate_match(tl_a, known_a, known_c, len(events), int(p["merge_gap_s"]))
    return build_curve(steps, matches, subjects, protocol, events)


def interpolate_sensitivity(fa: np.ndarray, sensitivity: np.ndarray, target: float) -> float:
    """Sensitivity at FA/h `target`, interpolated on log FA/h down to the FA/h peak; NaN outside the observed range.
    `fa` and `sensitivity` run from the strictest threshold down."""
    if not target > 0 or not np.isfinite(fa).any():
        return np.nan
    peak = int(np.nanargmax(fa))
    f, s = fa[:peak + 1], sensitivity[:peak + 1]
    keep = f > 0
    f, s = f[keep], s[keep]
    if not len(f) or target < f.min() or target > f.max():
        return np.nan
    x, inverse = np.unique(np.log(np.maximum.accumulate(f)), return_inverse=True)
    y = np.full(len(x), -np.inf)
    np.maximum.at(y, inverse, s)
    return float(np.interp(np.log(target), x, y))


def _pooled_curve(curve: Curve, ix=None) -> dict:
    ix = np.arange(curve.detected.shape[1]) if ix is None else ix
    with np.errstate(invalid="ignore", divide="ignore"):
        return {"fa": curve.false_alarms[:, ix].sum(1) / curve.hours[ix].sum(),
                "sensitivity": curve.detected[:, ix].sum(1) / curve.n_events[ix].sum(),
                "short": curve.detected_short[:, ix].sum(1) / curve.n_short[ix].sum()}


def _at_step_zero(curve: Curve, fa: np.ndarray) -> float:
    return float(fa[np.flatnonzero(curve.steps == 0)[0]])


def matched_fa_rows(curves: dict, references=REFERENCES, n_boot: int = N_BOOT, seed: int = SEED) -> list[dict]:
    """Sensitivity (all, < 60 s) of each fusion method against each reference at matched FA/h, with bootstrap CIs."""
    methods = list(curves)
    n_patients = curves[methods[0]].detected.shape[1]
    idx = bootstrap_indices(n_patients, n_boot, seed)

    def points(ix=None) -> dict:
        pooled = {m: _pooled_curve(curves[m], ix) for m in methods}
        lowest = min(_at_step_zero(curves[m], pooled[m]["fa"]) for m in methods)
        out = {}
        for name, target in [*((f"{p:g}", p) for p in MATCH_POINTS), ("lowest_realised", lowest)]:
            out[name] = {"fa_value": target}
            for m in methods:
                p = pooled[m]
                out[name][m] = (interpolate_sensitivity(p["fa"], p["sensitivity"], target),
                                interpolate_sensitivity(p["fa"], p["short"], target))
        return out

    observed = points()
    resampled = [points(row) for row in idx]
    rows = []
    for name, obs in observed.items():
        for method in (m for m in methods if m in METHODS):
            for ref in references:
                row = {"fa_point": name, "fa_value": obs["fa_value"], "method": method, "reference": ref,
                       "sensitivity_method": obs[method][0], "sensitivity_ref": obs[ref][0],
                       "sensitivity_short_method": obs[method][1], "sensitivity_short_ref": obs[ref][1]}
                for i, label in enumerate(("d_sensitivity", "d_sensitivity_short")):
                    v = np.array([b[name][method][i] - b[name][ref][i] for b in resampled])
                    row[label] = obs[method][i] - obs[ref][i]
                    valid = np.isfinite(v)
                    lo, hi = np.percentile(v[valid], [2.5, 97.5]) if valid.any() else (np.nan, np.nan)
                    row.update({f"{label}_ci_low": float(lo), f"{label}_ci_high": float(hi),
                                f"{label}_n_valid_boot": int(valid.sum())})
                rows.append(row)
    return rows


# ---- reporting ----------------------------------------------------------------------

def compare(name: str, ref: str, a: dict, r: dict, protocol: str, target: float, analysis: str, spec: Spec,
            excluded=()) -> dict:
    row = comparison_row(name, ref, False, protocol, target, a, r, spec.n_boot)
    row.update(simultaneous_intervals(r["table"], a["table"], spec.n_boot, spec.seed))
    row.update(role=METHODS[name], analysis=analysis, n_patients=len(a["table"]), excluded_patients=" ".join(map(str, excluded)),
               post_hoc=analysis != ALL_PATIENTS, stage=STAGE_1_LABEL)
    row["primary"] = name == PRIMARY_METHOD and ref == PRIMARY_REFERENCE and analysis == ALL_PATIENTS \
        and protocol == MAJORITY.name and bool(np.isclose(target, PRIMARY_TARGET))
    row["success"] = fusion_success(row["d_sensitivity_short_ci_low"], row["fa_per_h_arm"],
                                    row["d_sensitivity_ci_low"]) if row["primary"] else None
    return row


def duration_rows(tables: dict, spec: Spec, ref: str = PRIMARY_REFERENCE) -> list[dict]:
    """Overall, < 60 s, >= 60 s and DURATION_LABELS bins: counts, concordance with `ref`, patient-bootstrap CIs."""
    base = tables[ref]["events"].set_index("event_row").sort_index()
    subjects = np.sort(tables[ref]["table"].subject_id.to_numpy())
    idx = bootstrap_indices(len(subjects), spec.n_boot, spec.seed)
    pos = np.searchsorted(subjects, base.subject_id.to_numpy())
    bins = np.asarray(duration_bin(base.duration_s), dtype=object)
    duration = base.duration_s.to_numpy()
    scopes = [("all", np.ones(len(base), bool)), ("<60 s", duration < SHORT_S), (">=60 s", duration >= SHORT_S),
              *((label, bins == label) for label in DURATION_LABELS)]
    rows = []
    for method, t in tables.items():
        det = t["events"].set_index("event_row").loc[base.index].detected.to_numpy(bool)
        det_ref = base.detected.to_numpy(bool)
        for scope, mask in scopes:
            n = np.bincount(pos[mask], minlength=len(subjects)).astype(float)
            d, d_ref = (np.bincount(pos[mask & x], minlength=len(subjects)).astype(float) for x in (det, det_ref))
            with np.errstate(invalid="ignore", divide="ignore"):
                s_boot = d[idx].sum(1) / n[idx].sum(1)
                delta = s_boot - d_ref[idx].sum(1) / n[idx].sum(1)
            s_lo, s_hi = np.nanpercentile(s_boot, [2.5, 97.5]) if np.isfinite(s_boot).any() else (np.nan, np.nan)
            d_lo, d_hi = np.nanpercentile(delta, [2.5, 97.5]) if np.isfinite(delta).any() else (np.nan, np.nan)
            total = n.sum()
            rows.append({"method": method, "reference": ref, "scope": scope, "n_events": int(total), "n_detected": int(d.sum()),
                         "sensitivity": d.sum() / total if total else np.nan, "sensitivity_ci_low": float(s_lo),
                         "sensitivity_ci_high": float(s_hi), "n_detected_ref": int(d_ref.sum()),
                         "d_sensitivity": (d.sum() - d_ref.sum()) / total if total else np.nan,
                         "d_sensitivity_ci_low": float(d_lo), "d_sensitivity_ci_high": float(d_hi),
                         "both": int((det & det_ref & mask).sum()), "method_only": int((det & ~det_ref & mask).sum()),
                         "ref_only": int((~det & det_ref & mask).sum()), "neither": int((~det & ~det_ref & mask).sum()),
                         "underpowered": scope == DURATION_LABELS[0]})
    return rows


def influence_rows(arm: dict, ref: dict) -> list[dict]:
    """Change in short and overall sensitivity (arm - reference) without each seizure patient in turn."""
    m = arm["table"].merge(ref["table"], on="subject_id", suffixes=("_arm", "_ref"))
    m = m.merge(arm["patients"][["subject_id", "fold"]], on="subject_id")

    def delta(frame):
        short = frame.n_detected_short_arm.sum() / frame.n_events_short_arm.sum() \
            - frame.n_detected_short_ref.sum() / frame.n_events_short_ref.sum() if frame.n_events_short_arm.sum() else np.nan
        overall = frame.n_detected_arm.sum() / frame.n_events_arm.sum() - frame.n_detected_ref.sum() / frame.n_events_ref.sum() \
            if frame.n_events_arm.sum() else np.nan
        return short, overall

    full_short, full_overall = delta(m)
    rows = []
    for sid in m.subject_id[m.n_events_arm > 0]:
        short, overall = delta(m[m.subject_id != sid])
        rows.append({"left_out": int(sid), "fold": int(m.fold[m.subject_id == sid].iloc[0]), "d_short": short,
                     "d_overall": overall, "d_short_full": full_short, "d_overall_full": full_overall})
    return rows


def per_patient_frame(t: dict, ref: dict, key: dict) -> pd.DataFrame:
    gained = t["patients"].n_detected.to_numpy() - ref["patients"].set_index("subject_id").n_detected.reindex(
        t["patients"].subject_id).to_numpy()
    short = t["table"].set_index("subject_id").reindex(t["patients"].subject_id)
    return t["patients"].assign(n_events_short=short.n_events_short.to_numpy(), n_detected_short=short.n_detected_short.to_numpy(),
                                d_detected_vs_reference=gained, change=np.select([gained > 0, gained < 0], ["gain", "loss"], "same"),
                                none_detected=(t["patients"].n_events > 0) & (t["patients"].n_detected == 0), **key)


def window_metrics(pred: pd.DataFrame) -> pd.DataFrame:
    """Per fold: AUROC and AUPRC on eligible windows labelled 0/1."""
    keep = pred.eligible.to_numpy(bool) & np.isin(pred.label.to_numpy(), [0, 1])
    rows = []
    for fold, g in pred[keep].groupby("fold"):
        rows.append({"fold": int(fold), "auroc": roc_auc_score(g.label, g.score), "auprc": average_precision_score(g.label, g.score)})
    return pd.DataFrame(rows)


# ---- tasks and checkpoints ----------------------------------------------------------

@dataclass(frozen=True)
class Task:
    kind: str                 # scored, two_gate, reference
    analysis: str
    method: str
    protocol: str
    outer: int | None = None
    target: float | None = None

    @property
    def name(self) -> str:
        parts = [self.analysis, self.method, self.protocol]
        if self.outer is not None:
            parts.append(f"outer{self.outer}")
        if self.target is not None:
            parts.append(f"fa{self.target:g}")
        return "__".join(parts)


def task_list(spec: Spec, folds) -> list[Task]:
    """The primary method's first outer fold runs first, so the projection is available early."""
    outer = [int(f) for f in folds]
    tasks = [Task("scored", ALL_PATIENTS, m, p, f) for f in outer for m in SCORED_METHODS for p in spec.protocols]
    tasks += [Task("two_gate", ALL_PATIENTS, "F3", p, f, t) for f in outer for p in spec.protocols for t in spec.fa_targets]
    tasks += [Task("scored", EXCLUDE_SELECTION, PRIMARY_METHOD, MAJORITY.name, f) for f in outer]
    tasks += [Task("reference", EXCLUDE_SELECTION, arm, MAJORITY.name) for arm in ARMS]
    return tasks


def fingerprint(spec: Spec, input_hashes: dict, source_sha: str) -> str:
    text = json.dumps({"spec": spec.as_dict(), "inputs": input_hashes, "source": source_sha}, sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()


def load_checkpoint(path: Path, fp: str):
    """The stored result, or None if absent or unreadable. A checkpoint of another specification is refused."""
    if not path.exists():
        return None
    try:
        stored = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    if stored.get("fingerprint") != fp:
        raise SystemExit(f"{path} was written by another specification or code version; use a new --out-dir")
    return stored["result"]


def task_frame(df: pd.DataFrame, task: Task, spec: Spec) -> pd.DataFrame:
    if task.analysis == EXCLUDE_SELECTION:
        return df[df.subject_id != spec.excluded_patient].reset_index(drop=True)
    return df


def run_task(task: Task, df: pd.DataFrame, annotations: dict, committed: dict, spec: Spec) -> dict:
    protocol = PROTOCOLS[task.protocol]
    frame = task_frame(df, task, spec)
    if task.kind == "scored":
        pred = frame[KEY_COLUMNS].assign(score=nested_scores(frame, task.method, task.outer))
        return select_scored(pred, annotations, protocol, task.outer, spec.configs, spec.fa_targets)
    if task.kind == "two_gate":
        cfg_a = committed["A1"][task.protocol][task.target][task.outer][0]
        cfg_c = committed["C1"][task.protocol][task.target][task.outer][0]
        return select_two_gate_fold(frame, annotations, protocol, task.target, task.outer, cfg_a, cfg_c,
                                    spec.two_gate_quantiles)
    if task.kind == "reference":
        return select_reference(margin_frame(frame, task.method), annotations, protocol, spec.configs, spec.fa_targets)
    raise ValueError(task.kind)


def load_committed(phase2_dir: Path, spec: Spec) -> dict:
    froc = Path(phase2_dir) / "froc"
    return {arm: {p: {t: load_assignments(froc, arm, FEATURE_SET_NAME, p, t)[METHOD] for t in spec.fa_targets}
                  for p in spec.protocols} for arm in ARMS}


# ---- final tables -------------------------------------------------------------------

def scored_assignment(results: dict, analysis: str, method: str, protocol: str, target: float, folds) -> dict:
    out = {}
    for f in folds:
        p = results[Task("scored", analysis, method, protocol, f).name][str(target)]
        out[f] = (as_config(p["config"]), float(p["threshold"]))
    return out


def scored_grids(results: dict, analysis: str, method: str, protocol: str, target: float, folds) -> dict:
    return {f: results[Task("scored", analysis, method, protocol, f).name][str(target)]["grid"] for f in folds}


def reference_grid(timelines: dict, assignment: dict) -> dict:
    """Phase 2's pooled threshold grid per fold, at that fold's smoothing."""
    out = {}
    for fold, (cfg, _) in assignment.items():
        tl = timelines[cfg.smooth]
        out[fold] = np.unique(np.quantile(tl.score[tl.evaluable], QUANTILES)).tolist()
    return out


def selected_rows(results: dict, spec: Spec, folds) -> list[dict]:
    rows = []
    for task in task_list(spec, folds):
        r = results[task.name]
        base = {"analysis": task.analysis, "method": task.method, "role": METHODS.get(task.method, "reference"),
                "protocol": task.protocol, "stage": STAGE_1_LABEL}
        if task.kind == "two_gate":
            rows.append({**base, "fold": task.outer, "fa_target": task.target, "config": str(r["config_a"]) + " | " + str(r["config_c"]),
                         "threshold": r["threshold_a"], "threshold_c": r["threshold_c"], "merge_gap_s": r["merge_gap_s"],
                         "other_sensitivity": r["other_sensitivity"], "other_fa_per_h": r["other_fa_per_h"],
                         "feasible": r["feasible"], "n_evaluated": r["n_evaluated"]})
        elif task.kind == "scored":
            for target, p in r.items():
                rows.append({**base, "fold": task.outer, "fa_target": float(target), "config": str(p["config"]),
                             "threshold": p["threshold"], "other_sensitivity": p["other_sensitivity"],
                             "other_fa_per_h": p["other_fa_per_h"]})
        else:
            for target, by_fold in r.items():
                rows += [{**base, "fold": int(f), "fa_target": float(target), "config": str(p["config"]), "threshold": p["threshold"]}
                         for f, p in by_fold.items()]
    return rows


def final_tables(df: pd.DataFrame, annotations: dict, results: dict, committed: dict, spec: Spec, guard: ResourceGuard) -> dict:
    """Every output table from the finished selections. Nothing is chosen here."""
    folds = sorted(int(f) for f in df.fold.unique())
    subjects = np.sort(df.subject_id.unique())
    frames = {m: held_out_frame(df, m) for m in SCORED_METHODS}
    frames.update({arm: margin_frame(df, arm) for arm in ARMS})
    scores = pd.concat([window_metrics(f).assign(method=m) for m, f in frames.items()], ignore_index=True)
    comparison, duration, matched, per_patient, per_fold, influence = [], [], [], [], [], []

    for protocol in (PROTOCOLS[p] for p in spec.protocols):
        for target in spec.fa_targets:
            guard.check()
            key = {"protocol": protocol.name, "fa_target": target}
            assignments = {arm: committed[arm][protocol.name][target] for arm in ARMS}
            for m in SCORED_METHODS:
                assignments[m] = scored_assignment(results, ALL_PATIENTS, m, protocol.name, target, folds)
            tables, timelines, events = {}, {}, None
            for m, a in assignments.items():
                timelines[m], events = protocol_timelines(frames[m], annotations, protocol, {c.smooth for c, _ in a.values()})
                tables[m] = timeline_tables(timelines[m], events, a, protocol)
            picks = {f: results[Task("two_gate", ALL_PATIENTS, "F3", protocol.name, f, target).name] for f in folds}
            tl_a, tl_c, _ = two_gate_timelines(df, annotations, protocol, {as_config(p["config_a"]).smooth for p in picks.values()},
                                               {as_config(p["config_c"]).smooth for p in picks.values()})
            combined, f3_assignment = two_gate_composite(tl_a, tl_c, picks)
            tables["F3"] = timeline_tables(combined, events, f3_assignment, protocol)

            curves = {}
            for m in [*SCORED_METHODS, *ARMS]:
                grids = reference_grid(timelines[m], assignments[m]) if m in ARMS else \
                    scored_grids(results, ALL_PATIENTS, m, protocol.name, target, folds)
                curves[m] = scored_curve(timelines[m], events, assignments[m], grids, protocol, spec.steps, subjects)
            curves["F3"] = two_gate_curve(tl_a, tl_c, events, picks, protocol, spec.steps, subjects)
            matched += [{**key, **r, "descriptive": True, "stage": STAGE_1_LABEL}
                        for r in matched_fa_rows(curves, REFERENCES, spec.n_boot, spec.seed)]

            top = (tables[PRIMARY_REFERENCE]["table"].sort_values(["n_events_short", "subject_id"], ascending=[False, True])
                   .head(spec.top_k_short).subject_id.astype(int).tolist())
            for method in METHODS:
                for ref in REFERENCES:
                    comparison.append(compare(method, ref, tables[method], tables[ref], protocol.name, target, ALL_PATIENTS, spec))
                    for analysis, excluded in [(EXCLUDE_EVAL, [spec.excluded_patient]), (EXCLUDE_TOP, top)]:
                        comparison.append(compare(method, ref, restrict(tables[method], excluded), restrict(tables[ref], excluded),
                                                  protocol.name, target, analysis, spec, excluded))
                influence += [{**key, "method": method, "reference": PRIMARY_REFERENCE, **r}
                              for r in influence_rows(tables[method], tables[PRIMARY_REFERENCE])]
            duration += [{**key, **r, "stage": STAGE_1_LABEL} for r in duration_rows(tables, spec)]
            for method, t in tables.items():
                row_key = {**key, "method": method, "role": METHODS.get(method, "reference")}
                per_patient.append(per_patient_frame(t, tables[PRIMARY_REFERENCE], row_key))
                f = t["patients"].groupby("fold")[["n_events", "n_detected", "n_false_alarms_protocol", "hours_protocol"]].sum()
                part = f.assign(sensitivity=f.n_detected / f.n_events, fa_per_h=f.n_false_alarms_protocol / f.hours_protocol, **row_key)
                per_fold.append(part.reset_index().merge(scores[scores.method == method].drop(columns="method"), on="fold", how="left"))

    comparison += selection_exclusion_rows(df, annotations, results, spec, folds)
    comparison = pd.DataFrame(comparison)
    tables_out = {"comparison.csv": comparison, "duration_bins.csv": pd.DataFrame(duration), "matched_fa.csv": pd.DataFrame(matched),
                  "per_patient.csv": pd.concat(per_patient, ignore_index=True), "per_fold.csv": pd.concat(per_fold, ignore_index=True),
                  "patient_influence.csv": pd.DataFrame(influence), "selected.csv": pd.DataFrame(selected_rows(results, spec, folds))}
    return tables_out


def selection_exclusion_rows(df: pd.DataFrame, annotations: dict, results: dict, spec: Spec, folds) -> list[dict]:
    """F2 against C1 and A1 with the excluded patient removed from normalisation, selection and metrics (majority)."""
    frame = df[df.subject_id != spec.excluded_patient].reset_index(drop=True)
    pred = held_out_frame(frame, PRIMARY_METHOD)
    rows = []
    for target in spec.fa_targets:
        assignment = scored_assignment(results, EXCLUDE_SELECTION, PRIMARY_METHOD, MAJORITY.name, target, folds)
        tables = {PRIMARY_METHOD: arm_tables(pred, annotations, MAJORITY, assignment)}
        for arm in ARMS:
            chosen = results[Task("reference", EXCLUDE_SELECTION, arm, MAJORITY.name).name][str(target)]
            a = {int(f): (as_config(p["config"]), float(p["threshold"])) for f, p in chosen.items()}
            tables[arm] = arm_tables(margin_frame(frame, arm), annotations, MAJORITY, a)
        for ref in REFERENCES:
            rows.append(compare(PRIMARY_METHOD, ref, tables[PRIMARY_METHOD], tables[ref], MAJORITY.name, target, EXCLUDE_SELECTION,
                                spec, [spec.excluded_patient]))
    return rows


def summary_text(comparison: pd.DataFrame) -> str:
    primary = comparison[comparison.primary == True]                          # noqa: E712
    show = ["arm", "reference", "role", "analysis", "protocol", "fa_target", "sensitivity_arm", "sensitivity_ref", "d_sensitivity_ci_low",
            "sensitivity_short_arm", "sensitivity_short_ref", "d_sensitivity_short_ci_low", "d_sensitivity_short_ci_high",
            "d_sensitivity_short_ci98_low", "d_sensitivity_short_ci98_high", "fa_per_h_arm", "primary", "success"]
    verdict = "not available" if primary.empty else ("met" if bool(primary.success.iloc[0]) else "not met")
    main = comparison[(comparison.analysis == ALL_PATIENTS)]
    return (f"# Short-seizure fusion of A1 and C1\n\n**{STAGE_1_LABEL}.**\n\n"
            f"Pre-specified primary rule (F2 vs C1, majority, postprocessed, <= 1 FA/h): **{verdict}**.\n\n"
            "F1 is secondary and F3 exploratory: neither can replace F2. Patient-exclusion analyses are post hoc. "
            "The hypothesis came from held-out A1/C1 discordance, so only an independent dataset would be confirmatory.\n\n"
            + md_table(main[show]) + "\n")


# ---- the run ------------------------------------------------------------------------

def run_gate(df, annotations, spec, phase2_dir, out_dir, ckpt, fp, guard, n_jobs, log) -> None:
    path = ckpt / "gate.json"
    stored = load_checkpoint(path, fp)
    if stored is None:
        log("reproduction gate: selecting A1 and C1 again")
        check = reproduction_gate(df, annotations, spec, phase2_dir, min(n_jobs, 2))
        atomic_write(out_dir / "reproduction_check.csv", check.to_csv(index=False).encode(), guard)
        write_json(path, {"fingerprint": fp, "result": {"passed": bool(check.passed.all()), "n_compared": len(check)}}, guard)
        stored = {"passed": bool(check.passed.all()), "n_compared": len(check)}
    log(f"reproduction gate: {'passed' if stored['passed'] else 'FAILED'} ({stored['n_compared']} values)")
    if not stored["passed"]:
        raise GateFailed("A1/C1 do not reproduce Phase 2; see reproduction_check.csv")


class GateFailed(SystemExit):
    pass


def run_experiment(df: pd.DataFrame, annotations: dict, spec: Spec, out_dir: Path, phase2_dir: Path, guard: ResourceGuard,
                   input_hashes: dict, n_jobs: int = MAX_WORKERS, gate_only: bool = False, rerun_reason: str | None = None) -> str:
    """Returns the final status: gate_passed, complete or stopped. Raises GateFailed if Phase 2 is not reproduced."""
    if n_jobs > MAX_WORKERS:
        raise SystemExit(f"at most {MAX_WORKERS} workers are allowed")
    check_out_dir(out_dir)
    out_dir = Path(out_dir)
    ckpt = out_dir / "checkpoints"
    ckpt.mkdir(parents=True, exist_ok=True)
    source_sha = sha256_file(Path(__file__))
    fp = fingerprint(spec, input_hashes, source_sha)
    manifest_path = out_dir / "run_manifest.json"
    previous = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    if previous.get("status") == "complete":
        raise SystemExit(f"{out_dir} already holds a complete run; a rerun needs a new --out-dir and --rerun-reason")

    def log(message: str) -> None:
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {message}\n"
        print(line, end="", flush=True)
        encoded = line.encode()
        guard.check_write(len(encoded))
        with open(out_dir / "run.log", "ab") as handle:
            handle.write(encoded)

    def manifest(status: str, **extra) -> None:
        head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=Path(__file__).parent).stdout.strip()
        write_json(manifest_path, {"status": status, "stage": STAGE_1_LABEL, "spec": spec.as_dict(), "input_sha256": input_hashes,
                                   "source_sha256": source_sha, "fingerprint": fp, "git_head": head, "rerun_reason": rerun_reason,
                                   "primary_method": PRIMARY_METHOD, "roles": METHODS, "n_jobs": n_jobs, **extra}, guard)

    try:
        guard.check_start()
        manifest("running")
        with guard.watching():
            run_gate(df, annotations, spec, phase2_dir, out_dir, ckpt, fp, guard, n_jobs, log)
            if gate_only:
                manifest("gate_passed")
                return "gate_passed"
            committed = load_committed(phase2_dir, spec)
            folds = sorted(int(f) for f in df.fold.unique())
            tasks = task_list(spec, folds)
            results = {}
            pending = []
            for task in tasks:
                stored = load_checkpoint(ckpt / f"{task.name}.json", fp)
                if stored is None:
                    pending.append(task)
                else:
                    results[task.name] = stored
            log(f"{len(tasks) - len(pending)} of {len(tasks)} selection tasks already checkpointed")
            started, n_done = time.time(), 0
            for i in range(0, len(pending), n_jobs):
                guard.check()
                chunk = pending[i:i + n_jobs]
                outputs = Parallel(n_jobs=n_jobs)(delayed(run_task)(t, df, annotations, committed, spec) for t in chunk)
                for task, output in zip(chunk, outputs):
                    write_json(ckpt / f"{task.name}.json", {"fingerprint": fp, "result": output}, guard)
                    results[task.name] = output
                    n_done += 1
                log(f"{n_done} of {len(pending)} pending tasks done")
                guard.check_projection(n_done, len(pending), time.time() - started)
            guard.check()
            tables = final_tables(df, annotations, results, committed, spec, guard)
            guard.check_write(FINAL_WRITE_ESTIMATE_BYTES)
            for name, table in tables.items():
                atomic_write(out_dir / name, table.to_csv(index=False).encode(), guard)
            atomic_write(out_dir / "summary.md", summary_text(tables["comparison.csv"]).encode(), guard)
            manifest("complete")
            log(f"saved {out_dir}")
            return "complete"
    except ResourceStop as e:
        with contextlib.suppress(ResourceStop):
            log(f"STOPPED: {e}")
            manifest("stopped", stopped_by=str(e))
        return "stopped"
    except GateFailed:
        with contextlib.suppress(ResourceStop):
            manifest("gate_failed")
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--confirm-real-data", action="store_true", help="required: acknowledges a real-data run was approved")
    parser.add_argument("--gate-only", action="store_true", help="run the reproduction gate and stop")
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--n-jobs", type=int, default=MAX_WORKERS)
    parser.add_argument("--rerun-reason", default=None, help="required when this repeats an earlier complete run")
    args = parser.parse_args()
    if not args.confirm_real_data:
        raise SystemExit("refusing to touch real predictions without --confirm-real-data")
    if OUT_DIR.joinpath("run_manifest.json").exists() and args.out_dir.resolve() != OUT_DIR.resolve() and not args.rerun_reason:
        raise SystemExit("an earlier run exists; a second output directory needs --rerun-reason")
    from threadpoolctl import threadpool_limits
    os.nice(10)
    guard = ResourceGuard(args.out_dir)
    df, hashes = load_inputs()
    annotations = load_all_annotations(df.subject_id.unique())
    with threadpool_limits(limits=1):
        status = run_experiment(df, annotations, Spec(), args.out_dir, PHASE2_DIR, guard, hashes, args.n_jobs, args.gate_only,
                                args.rerun_reason)
    raise SystemExit(0 if status in ("complete", "gate_passed") else 3)


if __name__ == "__main__":
    main()
