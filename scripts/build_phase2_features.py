"""Phase 2 EEG pass: rebuild the window table and add the spike features, one iCloud recording at a time.

    .venv/bin/python scripts/build_phase2_features.py --pilot    # eeg16 and eeg13 only
    .venv/bin/python scripts/build_phase2_features.py --full     # all 79 recordings

The EDFs stay where they are (--raw-dir, default ~/Desktop/Helsinki/data/raw) and
are only ever read. For each recording, in order, stopping at the first problem:
  1. restore it from iCloud in place (`brctl download`), once, with a time limit;
  2. check it is complete: not a placeholder, size and mtime unchanged, size equal to
     what the EDF header implies, MD5 equal to the Zenodo record's when available;
  3. run the unchanged process_recording of build_feature_table.py, then compute
     the spike block (helsinki.spike_features) from a second, 64 Hz signal;
  4. write a shard (table, per-channel features, validity, spike block), reload
     it and check it equals what was computed;
  5. only then, and only if the file was a placeholder when this run first saw it,
     return it to iCloud (`brctl evict`) and check it is a placeholder of the same
     size and mtime.
A failed restore, check or eviction is reported and ends the run: nothing is
retried, and the file is left as it is. Existing complete shards are skipped, so
a run can be resumed after a problem is fixed.

--pilot also tests eviction on each file: after step 5 it restores the file again,
requires the same MD5 as before eviction, and evicts it again. It also times the
spike block on one core and checks the rebuilt windows against the committed
predictions.

Outputs, outside the repository, under the data root:
  processed_shards/eeg<N>.{parquet,npz,json}    per recording; deleted by hand once assembled
  processed/ (--full) or processed_pilot/ (--pilot):
    feature_table.parquet, feature_columns.json, channel_features.npy, channel_valid.npy,
    channel_index.parquet   as written by build_feature_table.py --channel-features
    spike_channel_features.npy    (n_windows, 18, 10) float32, SPIKE_FEATURES order
    spike_window_features.parquet SPIKE_COLUMNS, row-aligned with the table
Existing assembled files are never overwritten. Timings, memory, disk and any
failure go to results/phase2/pilot/run_report.json (or results/phase2/build/).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import resource
import shutil
import subprocess
import sys
import time
import traceback
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

import build_feature_table as builder
from helsinki import paths
from helsinki.io import is_dataless, load_recording
from helsinki.paths import DATA_ROOT, REPO_ROOT, SUBJECT_IDS
from helsinki.spike_features import (SPIKE_COLUMNS, SPIKE_FEATURES, WIDE_WINDOW_SAMPLES, preprocess_wideband, spike_block,
                                     spike_window_summary, wide_windows)

DEFAULT_RAW_DIR = Path.home() / "Desktop" / "Helsinki" / "data" / "raw"
SHARD_DIR = DATA_ROOT / "processed_shards"
PILOT_OUT = DATA_ROOT / "processed_pilot"
FULL_OUT = DATA_ROOT / "processed"
RESULTS_PHASE2 = REPO_ROOT / "results" / "phase2"
ZENODO_RECORD = "https://zenodo.org/api/records/2547147"

PILOT_SUBJECTS = (16, 13)              # smallest risk first: 64 MB, then the largest file (166 MB)
EDF_NAME = re.compile(r"eeg\d+\.edf")
BRCTL_TIMEOUT_S = 60
RESTORE_TIMEOUT_S = 600
EVICT_TIMEOUT_S = 120
POLL_S = 1.0
MIN_ALLOCATED_FRAC = 0.9
FREE_MARGIN_BYTES = 1_000_000_000
BENCH_ROWS = 1536


class ICloudError(RuntimeError):
    """iCloud restore, verification or eviction failed; the run stops."""


# ---- iCloud state -------------------------------------------------------------------

def check_target(path: Path, raw_dir: Path) -> None:
    """Only eeg<N>.edf directly inside raw_dir may be restored or evicted."""
    if path.parent.resolve() != raw_dir.resolve() or not EDF_NAME.fullmatch(path.name):
        raise ICloudError(f"refusing to touch {path}: not an EDF directly in {raw_dir}")


def file_state(path: Path) -> dict:
    st = os.stat(path)
    return {"dataless": is_dataless(path), "size": st.st_size, "allocated": st.st_blocks * 512, "mtime": st.st_mtime}


def brctl(action: str, path: Path) -> None:
    """One `brctl <action> <path>`; any failure raises and is not retried."""
    try:
        done = subprocess.run(["brctl", action, str(path)], capture_output=True, text=True, timeout=BRCTL_TIMEOUT_S)
    except (OSError, subprocess.TimeoutExpired) as e:
        raise ICloudError(f"brctl {action} {path.name}: {e}") from e
    output = (done.stdout + done.stderr).strip()
    if done.returncode != 0 or output.startswith("Usage:"):
        raise ICloudError(f"brctl {action} {path.name} failed (exit {done.returncode}): {output[:300]}")


def wait_until(condition, timeout_s: float, poll_s: float = POLL_S) -> bool:
    deadline = time.monotonic() + timeout_s
    while not condition():
        if time.monotonic() >= deadline:
            return False
        time.sleep(poll_s)
    return True


def restore(path: Path, timeout_s: float = RESTORE_TIMEOUT_S) -> float:
    """Bring a placeholder's content back in place; seconds taken (0 if it is already local)."""
    if not is_dataless(path):
        return 0.0
    t0 = time.monotonic()
    brctl("download", path)
    if not wait_until(lambda: not is_dataless(path), timeout_s):
        raise ICloudError(f"{path.name} still a placeholder after {timeout_s:.0f} s; stopping, not retrying")
    return time.monotonic() - t0


def edf_expected_size(path: Path) -> int:
    """File size implied by the EDF header: header blocks plus all data records (2 bytes per sample)."""
    with open(path, "rb") as f:
        head = f.read(256)
        n_records, ns = int(head[236:244]), int(head[252:256])
        signals = f.read(256 * ns)
    samples = [int(signals[216 * ns + i * 8: 216 * ns + (i + 1) * 8]) for i in range(ns)]
    return 256 * (ns + 1) + n_records * sum(samples) * 2


def file_md5(path: Path) -> str:
    digest = hashlib.md5()
    with open(path, "rb") as f:
        while block := f.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


def verify_restored(path: Path, before: dict, expected_md5: str | None) -> str:
    """Raise unless the restored file is complete and unchanged; its MD5."""
    state = file_state(path)
    if state["dataless"]:
        raise ICloudError(f"{path.name} is still a placeholder")
    if state["size"] != before["size"] or state["mtime"] != before["mtime"]:
        raise ICloudError(f"{path.name} changed: size {before['size']} -> {state['size']}, "
                          f"mtime {before['mtime']} -> {state['mtime']}")
    if state["allocated"] < MIN_ALLOCATED_FRAC * state["size"]:
        raise ICloudError(f"{path.name}: only {state['allocated']} of {state['size']} bytes are on disk")
    expected = edf_expected_size(path)
    if expected != state["size"]:
        raise ICloudError(f"{path.name}: {state['size']} bytes but the EDF header implies {expected}")
    md5 = file_md5(path)
    if expected_md5 is not None and md5 != expected_md5:
        raise ICloudError(f"{path.name}: MD5 {md5} differs from the expected {expected_md5}")
    return md5


def evict(path: Path, before: dict, timeout_s: float = EVICT_TIMEOUT_S) -> float:
    """Return a restored file to iCloud; only call for files that started as placeholders."""
    if not before["dataless"]:
        raise ICloudError(f"refusing to evict {path.name}: it was not a placeholder when this run started")
    t0 = time.monotonic()
    brctl("evict", path)
    if not wait_until(lambda: is_dataless(path), timeout_s):
        raise ICloudError(f"{path.name} not evicted after {timeout_s:.0f} s; it stays local, not retrying")
    state = file_state(path)
    if state["size"] != before["size"] or state["mtime"] != before["mtime"]:
        raise ICloudError(f"{path.name} changed by eviction: size {state['size']}, mtime {state['mtime']}")
    return time.monotonic() - t0


def verify_cloud_copy(path: Path, before: dict, md5: str, restore_timeout_s: float = RESTORE_TIMEOUT_S) -> dict:
    """After an eviction: restore again, require the same MD5, evict again."""
    restore_s = restore(path, restore_timeout_s)
    verify_restored(path, before, md5)
    evict_s = evict(path, before)
    return {"second_restore_s": restore_s, "second_evict_s": evict_s, "cloud_copy_md5_matches": True}


def zenodo_md5s() -> dict[str, str]:
    """{file name: md5} from the public record's metadata; empty if it cannot be fetched."""
    try:
        request = urllib.request.Request(ZENODO_RECORD, headers={"User-Agent": "helsinki-phase2-build"})
        with urllib.request.urlopen(request, timeout=60) as response:
            record = json.load(response)
        return {f["key"]: f["checksum"].removeprefix("md5:") for f in record["files"] if f["key"].endswith(".edf")}
    except Exception as e:
        print(f"Zenodo checksums unavailable ({e}); relying on the EDF header size check", flush=True)
        return {}


# ---- shards -------------------------------------------------------------------------

def shard_paths(shard_dir: Path, subject_id: int) -> dict[str, Path]:
    return {ext: shard_dir / f"eeg{subject_id}.{ext}" for ext in ("parquet", "npz", "json")}


def shard_complete(shard_dir: Path, subject_id: int) -> bool:
    """The JSON marker is written last, after the shard has been reloaded and compared."""
    return all(p.exists() for p in shard_paths(shard_dir, subject_id).values())


def load_shard(shard_dir: Path, subject_id: int):
    p = shard_paths(shard_dir, subject_id)
    with np.load(p["npz"]) as z:
        arrays = {k: z[k] for k in z.files}
    return pd.read_parquet(p["parquet"]), arrays


def save_and_verify_shard(shard_dir: Path, subject_id: int, table: pd.DataFrame, arrays: dict[str, np.ndarray],
                          meta: dict) -> None:
    """Write atomically, reload, require equality with what was computed, then write the marker."""
    p = shard_paths(shard_dir, subject_id)
    p["json"].unlink(missing_ok=True)           # no marker until the new shard has been checked
    shard_dir.mkdir(parents=True, exist_ok=True)
    tmp_npz, tmp_parquet = p["npz"].with_name(f"tmp_{p['npz'].name}"), p["parquet"].with_name(f"tmp_{p['parquet'].name}")
    np.savez(tmp_npz, **arrays)
    table.to_parquet(tmp_parquet, index=False)
    os.replace(tmp_npz, p["npz"])
    os.replace(tmp_parquet, p["parquet"])

    saved_table, saved = load_shard(shard_dir, subject_id)
    pd.testing.assert_frame_equal(saved_table, table.reset_index(drop=True), check_exact=True)
    for name, a in arrays.items():
        if not np.array_equal(saved[name], a, equal_nan=a.dtype.kind == "f"):
            raise ValueError(f"eeg{subject_id}: saved {name} differs from the computed array")
    n = len(table)
    if not (saved["channel_feats"].shape == (n, 18, 58) and saved["channel_valid"].shape == (n, 18)
            and saved["spike"].shape == (n, 18, len(SPIKE_FEATURES))):
        raise ValueError(f"eeg{subject_id}: unexpected shard shapes for {n} windows")
    eligible = table.eligible.to_numpy(bool)
    if eligible.any() and not np.isfinite(saved["spike"][eligible]).any():
        raise ValueError(f"eeg{subject_id}: no finite spike features in eligible windows")
    p["json"].write_text(json.dumps(meta, indent=1))


def assemble(shard_dir: Path, out_dir: Path, subject_ids) -> None:
    """Concatenate shards in subject order into the layout of build_feature_table.py, plus the spike files."""
    if (out_dir / "feature_table.parquet").exists():
        raise SystemExit(f"{out_dir / 'feature_table.parquet'} exists; refusing to overwrite it")
    out_dir.mkdir(parents=True, exist_ok=True)
    tables, feats, valid, spike = [], [], [], []
    for sid in sorted(subject_ids):
        table, arrays = load_shard(shard_dir, sid)
        tables.append(table)
        feats.append(arrays["channel_feats"])
        valid.append(arrays["channel_valid"])
        spike.append(arrays["spike"])
    df = pd.concat(tables, ignore_index=True)
    df["subject_id"] = df["subject_id"].astype(np.int16)
    for col in builder.LABEL_COLUMNS:
        df[col] = df[col].astype(np.int8)
    df.to_parquet(out_dir / "feature_table.parquet", index=False)
    columns = {"id": builder.ID_COLUMNS, "labels": builder.LABEL_COLUMNS, "usability": builder.USABILITY_COLUMNS,
               "metadata": builder.METADATA_COLUMNS, "feature_set_1": builder.FEATURE_SET_1,
               "feature_set_2": builder.FEATURE_SET_2, "spike": SPIKE_COLUMNS,
               "rhythmicity_only": [c for c in builder.FEATURE_SET_2 if c not in builder.FEATURE_SET_1]}
    (out_dir / "feature_columns.json").write_text(json.dumps(columns, indent=1))
    channel_valid = np.concatenate(valid)
    spike_channels = np.concatenate(spike)
    np.save(out_dir / "channel_features.npy", np.concatenate(feats))
    np.save(out_dir / "channel_valid.npy", channel_valid)
    np.save(out_dir / "spike_channel_features.npy", spike_channels)
    df[["subject_id", "window_index"]].to_parquet(out_dir / "channel_index.parquet", index=False)
    spike_window_summary(spike_channels, channel_valid).to_parquet(out_dir / "spike_window_features.parquet", index=False)
    print(f"assembled {len(df)} windows, {df.subject_id.nunique()} subjects -> {out_dir}", flush=True)


# ---- one recording ------------------------------------------------------------------

def _usage() -> dict:
    return {"peak_rss_gb_self": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9,
            "peak_rss_gb_largest_child": resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1e9}


def _free_gb() -> float:
    return shutil.disk_usage(Path.home()).free / 1e9


def compute_recording(subject_id: int, n_jobs: int, bench: bool):
    """(table, arrays, seconds per step); `bench` also times the spike block on one core."""
    seconds = {}
    t0 = time.monotonic()
    table, channel_feats, channel_valid = builder.process_recording(subject_id)
    seconds["read_preprocess_features_s"] = time.monotonic() - t0

    t0 = time.monotonic()
    raw = load_recording(subject_id, preload=True)
    wide = preprocess_wideband(raw)
    del raw
    windows = wide_windows(wide, len(table))
    del wide
    rows = windows.reshape(-1, WIDE_WINDOW_SAMPLES)
    seconds["wideband_preprocess_s"] = time.monotonic() - t0

    t0 = time.monotonic()
    spike = spike_block(rows, n_jobs=n_jobs).reshape(len(table), 18, len(SPIKE_FEATURES)).astype(np.float32)
    seconds["spike_block_s"] = time.monotonic() - t0
    if bench:
        sample = rows[np.random.default_rng(0).choice(len(rows), min(BENCH_ROWS, len(rows)), replace=False)]
        t0 = time.monotonic()
        spike_block(sample, n_jobs=1)
        seconds["spike_block_1core_s_per_1000_rows"] = (time.monotonic() - t0) / len(sample) * 1000
    seconds["n_channel_windows"] = len(rows)
    return table, {"channel_feats": channel_feats, "channel_valid": channel_valid, "spike": spike}, seconds


def run_recording(subject_id: int, args, expected_md5: str | None, pilot: bool) -> dict:
    """Steps 1-5 of the module docstring for one recording; the report entry."""
    path = args.raw_dir / f"eeg{subject_id}.edf"
    check_target(path, args.raw_dir)
    entry = {"subject_id": subject_id, "free_gb": {"start": _free_gb()}}
    if shard_complete(args.shard_dir, subject_id):
        entry["skipped"] = "complete shard exists"
        return entry

    before = file_state(path)
    entry["state_before"] = before
    if before["dataless"] and shutil.disk_usage(Path.home()).free < before["size"] + FREE_MARGIN_BYTES:
        raise ICloudError(f"not enough free disk to restore {path.name}: {_free_gb():.2f} GB free")

    t_total = time.monotonic()
    entry["restore_s"] = restore(path, args.restore_timeout)
    entry["free_gb"]["after_restore"] = _free_gb()
    t0 = time.monotonic()
    md5 = verify_restored(path, before, expected_md5)
    entry["verify_s"] = time.monotonic() - t0
    entry["md5"], entry["md5_checked_against_zenodo"] = md5, expected_md5 is not None

    table, arrays, seconds = compute_recording(subject_id, args.n_jobs, bench=pilot)
    entry.update(seconds)
    entry["n_windows"] = len(table)
    entry["usage_after_compute"] = _usage()
    entry["free_gb"]["after_compute"] = _free_gb()

    t0 = time.monotonic()
    meta = {"subject_id": subject_id, "md5": md5, "n_windows": len(table), "source_size": before["size"]}
    save_and_verify_shard(args.shard_dir, subject_id, table, arrays, meta)
    entry["save_verify_shard_s"] = time.monotonic() - t0
    entry["shard_gb"] = sum(p.stat().st_size for p in shard_paths(args.shard_dir, subject_id).values()) / 1e9
    entry["free_gb"]["after_shard"] = _free_gb()

    # Features are safely on disk: only now may the local copy go back to iCloud.
    if before["dataless"]:
        entry["evict_s"] = evict(path, before)
        entry["free_gb"]["after_evict"] = _free_gb()
        if pilot:
            entry["eviction_test"] = verify_cloud_copy(path, before, md5, args.restore_timeout)
            entry["free_gb"]["after_eviction_test"] = _free_gb()
    else:
        entry["evict_s"] = None
    entry["state_after"] = file_state(path)
    entry["total_s"] = time.monotonic() - t_total
    entry["usage_final"] = _usage()
    return entry


# ---- pilot checks -------------------------------------------------------------------

def pilot_sanity(out_dir: Path, report_dir: Path) -> dict:
    """Rebuilt windows vs the committed predictions, NaN rates, and within-pilot AUROC of each spike feature."""
    from sklearn.metrics import roc_auc_score

    table = pd.read_parquet(out_dir / "feature_table.parquet")
    spike = pd.read_parquet(out_dir / "spike_window_features.parquet")
    pred = pd.read_parquet(REPO_ROOT / "results" / "predictions_SVC_set2.parquet")
    pred = pred[pred.subject_id.isin(table.subject_id.unique())].sort_values(["subject_id", "start_s"]).reset_index(drop=True)
    mine = table.sort_values(["subject_id", "start_s"]).reset_index(drop=True)
    same = {c: bool((mine[c].to_numpy() == pred[c].to_numpy()).all()) if len(mine) == len(pred) else False
            for c in ["subject_id", "start_s", "end_s", "label", "eligible"]}

    usable = (table.label.isin([0, 1]) & table.eligible & ~table.unusable).to_numpy()
    rows = []
    for name in SPIKE_FEATURES:
        for stat in ("median", "max"):
            column = spike[f"{name}_{stat}"].to_numpy()
            row = {"feature": f"{name}_{stat}", "nan_frac_eligible": float(np.isnan(column[table.eligible]).mean())}
            for sid in [None, *sorted(table.subject_id.unique())]:
                keep = usable & np.isfinite(column) & ((table.subject_id == sid).to_numpy() if sid is not None else True)
                y = table.label.to_numpy()[keep]
                key = "auroc_pooled" if sid is None else f"auroc_eeg{sid}"
                row[key] = float(roc_auc_score(y, column[keep])) if 0 < y.sum() < len(y) else np.nan
            rows.append(row)
    pd.DataFrame(rows).to_csv(report_dir / "spike_sanity.csv", index=False)
    return {"n_windows": len(table), "n_positive_training_windows": int((table.label.to_numpy()[usable] == 1).sum()),
            "n_negative_training_windows": int((table.label.to_numpy()[usable] == 0).sum()),
            "matches_committed_predictions": same}


# ---- main ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--pilot", action="store_true", help="only eeg16 and eeg13, with the eviction test")
    mode.add_argument("--full", action="store_true", help="all 79 recordings")
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--shard-dir", type=Path, default=SHARD_DIR)
    parser.add_argument("--n-jobs", type=int, default=os.cpu_count())
    parser.add_argument("--restore-timeout", type=float, default=RESTORE_TIMEOUT_S)
    args = parser.parse_args()

    paths.RAW_DIR = args.raw_dir                # read the EDFs where they are; annotations stay under DATA_ROOT
    subjects = PILOT_SUBJECTS if args.pilot else SUBJECT_IDS
    out_dir = PILOT_OUT if args.pilot else FULL_OUT
    report_dir = RESULTS_PHASE2 / ("pilot" if args.pilot else "build")
    report_dir.mkdir(parents=True, exist_ok=True)
    args.shard_dir.mkdir(parents=True, exist_ok=True)

    md5s = zenodo_md5s()
    report = {"mode": "pilot" if args.pilot else "full", "raw_dir": str(args.raw_dir), "n_jobs": args.n_jobs,
              "zenodo_md5_available": bool(md5s), "recordings": [], "failure": None}
    report_path = report_dir / "run_report.json"

    def write_report() -> None:
        report_path.write_text(json.dumps(report, indent=1))

    t_all = time.monotonic()
    for i, sid in enumerate(subjects, 1):
        print(f"[{i}/{len(subjects)}] eeg{sid}", flush=True)
        try:
            entry = run_recording(sid, args, md5s.get(f"eeg{sid}.edf"), args.pilot)
        except Exception as e:
            report["failure"] = {"subject_id": sid, "error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc(),
                                 "state_now": file_state(args.raw_dir / f"eeg{sid}.edf")}
            report["total_s"] = time.monotonic() - t_all
            write_report()
            print(f"STOPPED at eeg{sid}: {type(e).__name__}: {e}\nreport: {report_path}", flush=True)
            sys.exit(1)
        report["recordings"].append(entry)
        write_report()
        print(json.dumps({k: v for k, v in entry.items() if k not in ("state_before", "state_after", "md5")}), flush=True)

    t0 = time.monotonic()
    assemble(args.shard_dir, out_dir, subjects)
    report["assemble_s"] = time.monotonic() - t0
    report["assembled_gb"] = sum(p.stat().st_size for p in out_dir.iterdir()) / 1e9
    if args.pilot:
        report["sanity"] = pilot_sanity(out_dir, report_dir)
    report["total_s"] = time.monotonic() - t_all
    report["usage_final"] = _usage()
    report["free_gb_final"] = _free_gb()
    write_report()
    print(f"\ndone in {report['total_s'] / 60:.1f} min; report: {report_path}", flush=True)


if __name__ == "__main__":
    main()
