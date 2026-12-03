import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from helsinki.preprocessing import BIPOLAR_NAMES
from modeling.common import RESULTS_DIR
from modeling.phase2_evaluate import MAX_REALISED_FA, meets_success
from modeling.phase2_features import (ARMS, cap_positives, channel_labels, check_out_dir, fit_predict_aggregated,
                                      fit_predict_channels, load_channel_annotations, max_over_valid)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import build_phase2_features as build  # noqa: E402


# ---- the channel annotation spreadsheet ----------------------------------------------

def _xlsx(path, rows):
    """Minimal workbook: first row as shared strings, every later row as numbers."""
    letters = [chr(ord("A") + i) for i in range(21)]
    shared = "".join(f"<si><t>{v}</t></si>" for v in rows[0])
    cells = []
    for i, row in enumerate(rows, 1):
        kinds = [f'<c r="{letters[j]}{i}" t="s"><v>{j}</v></c>' if i == 1 else f'<c r="{letters[j]}{i}"><v>{v}</v></c>'
                 for j, v in enumerate(row)]
        cells.append(f'<row r="{i}">{"".join(kinds)}</row>')
    ns = 'xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"'
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("xl/sharedStrings.xml", f"<sst {ns}>{shared}</sst>")
        z.writestr("xl/worksheets/sheet1.xml", f"<worksheet {ns}><sheetData>{''.join(cells)}</sheetData></worksheet>")


def _row(sid, start, stop, marked=()):
    return [sid, start, stop, *[int(i in marked) for i in range(18)]]


def test_spreadsheet_parsing_drops_reversed_and_empty_rows(tmp_path):
    path = tmp_path / "c.xlsx"
    _xlsx(path, [["FILE ID", "Start", "Stop", *BIPOLAR_NAMES],
                 _row(1, 10, 40, (0, 17)), _row(69, 3767, 3747, (1,)), _row(13, 175, 293)])
    kept, dropped = load_channel_annotations(path)
    assert kept.subject_id.tolist() == [1] and kept[BIPOLAR_NAMES[17]].iloc[0] == 1 and kept[BIPOLAR_NAMES[1]].iloc[0] == 0
    assert sorted(dropped.subject_id) == [13, 69]


def test_spreadsheet_refuses_an_unexpected_channel_order(tmp_path):
    path = tmp_path / "c.xlsx"
    _xlsx(path, [["FILE ID", "Start", "Stop", *BIPOLAR_NAMES[::-1]], _row(1, 10, 40, (0,))])
    with pytest.raises(ValueError, match="channel"):
        load_channel_annotations(path)


def _seizures(rows):
    return pd.DataFrame([{"subject_id": s, "start_s": a, "stop_s": b, **{n: int(i in m) for i, n in enumerate(BIPOLAR_NAMES)}}
                         for s, a, b, m in rows])


def test_channel_labels():
    table = pd.DataFrame({"subject_id": [1, 1, 1, 2, 2], "start_s": [0.0, 6.0, 60.0, 0.0, 6.0],
                          "end_s": [12.0, 18.0, 72.0, 12.0, 18.0], "label": [0, 1, 1, 1, -1]})
    labels = channel_labels(table, _seizures([(1, 10, 40, (2, 5)), (1, 14, 30, (7,))]))
    assert (labels[0] == 0).all()                                    # a negative window: every channel is negative
    assert np.flatnonzero(labels[1] == 1).tolist() == [2, 5, 7] and (labels[1][[0, 1, 3]] == -1).all()   # union of rows
    assert (labels[2] == -1).all()                                   # positive window with no spreadsheet row: excluded
    assert (labels[3:] == -1).all()                                  # other patient: no row; ambiguous stays excluded


# ---- training pieces -----------------------------------------------------------------

def test_cap_positives_keeps_all_negatives_and_is_deterministic():
    y = np.r_[np.ones(50, int), np.zeros(30, int)]
    a, b = cap_positives(y, max_positive=10), cap_positives(y, max_positive=10)
    np.testing.assert_array_equal(a, b)
    assert (y[a] == 1).sum() == 10 and (y[a] == 0).sum() == 30 and (np.diff(a) > 0).all()
    assert len(cap_positives(y, max_positive=100)) == 80


def test_max_over_valid_ignores_invalid_channels_and_never_alarms_without_one():
    scores = np.array([[1.0, 5.0], [2.0, 3.0], [9.0, 9.0]])
    valid = np.array([[True, False], [True, True], [False, False]])
    np.testing.assert_array_equal(max_over_valid(scores, valid), [1.0, 3.0, 1.0])


class _Recorder:
    """Scores with the first feature and remembers what it was trained on."""
    seen = {}

    def fit(self, X, y):
        _Recorder.seen = {"X": X.copy(), "y": np.asarray(y).copy()}
        return self

    def decision_function(self, X):
        return X[:, 0]


def test_channel_training_excludes_held_out_invalid_and_unlabelled_rows():
    n, folds = 6, np.array([0, 0, 1, 1, 2, 2])
    features = np.zeros((n, 18, 3), float)
    for w in range(n):
        features[w, :, 0] = w * 100 + np.arange(18)              # encodes (window, channel)
    labels = np.full((n, 18), -1, np.int8)
    labels[[2, 4], 3] = 1
    labels[3] = 0
    labels[5, :] = 0
    valid = np.ones((n, 18), bool)
    valid[3, 7] = False
    trainable = np.ones(n, bool)
    eligible = np.ones(n, bool)
    eligible[1] = False
    fold, scores, _, n_rows = fit_predict_channels(features, labels, valid, folds, trainable, eligible, 0, factory=_Recorder)
    seen = _Recorder.seen["X"][:, 0]
    assert fold == 0 and n_rows == 2 + 17 + 18
    assert (seen >= 200).all()                                    # neither held-out window is used
    assert 307 not in seen                                        # invalid channel is dropped
    assert {203, 403} <= set(seen) and 200 not in seen            # unmarked channels of positive windows are excluded
    assert scores.shape == (2, 18) and scores[0, 5] == 5 and np.isnan(scores[1]).all()   # ineligible window not scored


def test_aggregated_training_never_sees_the_held_out_fold():
    X = np.arange(10.0)[:, None]
    y = np.array([0, 1] * 5)
    folds = np.array([0, 0, 1, 1, 2, 2, 3, 3, 4, 4])
    trainable = np.ones(10, bool)
    trainable[9] = False
    fold, scores, _ = fit_predict_aggregated(X, y, folds, trainable, 2, factory=_Recorder)
    assert fold == 2 and set(_Recorder.seen["X"][:, 0]) == {0, 1, 2, 3, 6, 7, 8}
    np.testing.assert_array_equal(scores, [4, 5])


def test_outputs_must_stay_inside_results_phase2(tmp_path):
    check_out_dir(RESULTS_DIR / "phase2")
    check_out_dir(RESULTS_DIR / "phase2" / "pilot")
    for bad in [RESULTS_DIR, RESULTS_DIR / "events", RESULTS_DIR / "phase1" / "froc", RESULTS_DIR / "dual_threshold", tmp_path]:
        with pytest.raises(SystemExit):
            check_out_dir(bad)


def test_five_arms_are_the_planned_ones():
    assert set(ARMS) == {"A1", "S", "C0", "C1"}


@pytest.mark.parametrize("gain, ci_low, fa, expected", [(0.05, 0.001, 1.0, True), (0.049, 0.01, 1.0, False),
                                                       (0.08, 0.0, 1.0, False), (0.08, 0.01, MAX_REALISED_FA + 0.01, False),
                                                       (0.08, 0.01, MAX_REALISED_FA, True)])
def test_success_rule(gain, ci_low, fa, expected):
    assert meets_success(gain, ci_low, fa) is expected


# ---- iCloud safeguards ---------------------------------------------------------------

def _edf_bytes(n_records=2, samples=(4, 8)):
    ns = len(samples)
    head = bytearray(b" " * 256)
    head[236:244] = str(n_records).ljust(8).encode()
    head[252:256] = str(ns).ljust(4).encode()
    signals = bytearray(b" " * (256 * ns))
    for i, s in enumerate(samples):
        signals[216 * ns + i * 8: 216 * ns + (i + 1) * 8] = str(s).ljust(8).encode()
    return bytes(head + signals + b"\0" * (n_records * sum(samples) * 2))


def _state(tmp_file, dataless=False):
    st = tmp_file.stat()
    return {"dataless": dataless, "size": st.st_size, "allocated": st.st_size, "mtime": st.st_mtime}


@pytest.fixture
def edf(tmp_path, monkeypatch):
    path = tmp_path / "eeg7.edf"
    path.write_bytes(_edf_bytes())
    monkeypatch.setattr(build, "is_dataless", lambda p: False)
    monkeypatch.setattr(build, "file_state", lambda p: _state(p))
    return path


def test_check_target_refuses_anything_but_a_recording_in_the_raw_folder(tmp_path):
    build.check_target(tmp_path / "eeg1.edf", tmp_path)
    for bad in [tmp_path / "notes.txt", tmp_path / "sub" / "eeg1.edf", tmp_path / "eeg1.edf.bak"]:
        with pytest.raises(build.ICloudError):
            build.check_target(bad, tmp_path)


def test_edf_expected_size(edf):
    assert build.edf_expected_size(edf) == 256 * 3 + 2 * 12 * 2 == edf.stat().st_size


def test_verify_restored_accepts_a_complete_file_and_catches_truncation_and_md5(edf):
    before = _state(edf)
    md5 = build.verify_restored(edf, before, None)
    assert build.verify_restored(edf, before, md5) == md5
    with pytest.raises(build.ICloudError, match="MD5"):
        build.verify_restored(edf, before, "0" * 32)
    data = edf.read_bytes()
    edf.write_bytes(data[:-2])
    with pytest.raises(build.ICloudError):
        build.verify_restored(edf, _state(edf), None)


def test_verify_restored_rejects_a_placeholder_or_a_changed_file(edf, monkeypatch):
    before = _state(edf)
    with pytest.raises(build.ICloudError, match="changed"):
        build.verify_restored(edf, {**before, "mtime": before["mtime"] - 5}, None)
    monkeypatch.setattr(build, "file_state", lambda p: _state(p, dataless=True))
    with pytest.raises(build.ICloudError, match="placeholder"):
        build.verify_restored(edf, before, None)


def test_restore_stops_after_one_attempt_when_the_file_stays_a_placeholder(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(build, "is_dataless", lambda p: True)
    monkeypatch.setattr(build, "brctl", lambda action, path: calls.append(action))
    with pytest.raises(build.ICloudError, match="not retrying"):
        build.restore(tmp_path / "eeg1.edf", timeout_s=0.01)
    assert calls == ["download"]


def test_restore_does_nothing_for_a_local_file(tmp_path, monkeypatch):
    monkeypatch.setattr(build, "is_dataless", lambda p: False)
    monkeypatch.setattr(build, "brctl", lambda *a: pytest.fail("no brctl for a local file"))
    assert build.restore(tmp_path / "eeg1.edf") == 0.0


def test_evict_refuses_a_file_that_was_local_when_the_run_started(edf, monkeypatch):
    monkeypatch.setattr(build, "brctl", lambda *a: pytest.fail("must not evict"))
    with pytest.raises(build.ICloudError, match="refusing"):
        build.evict(edf, _state(edf, dataless=False))


def test_evict_stops_when_the_file_does_not_become_a_placeholder(edf, monkeypatch):
    calls = []
    monkeypatch.setattr(build, "brctl", lambda action, path: calls.append(action))
    with pytest.raises(build.ICloudError, match="not retrying"):
        build.evict(edf, _state(edf, dataless=True), timeout_s=0.01)
    assert calls == ["evict"]


def test_cloud_copy_check_requires_the_same_md5(edf, monkeypatch):
    before = _state(edf, dataless=True)
    monkeypatch.setattr(build, "restore", lambda path, timeout: 1.5)
    monkeypatch.setattr(build, "evict", lambda path, b: 0.5)
    md5 = build.file_md5(edf)
    assert build.verify_cloud_copy(edf, before, md5)["cloud_copy_md5_matches"] is True
    with pytest.raises(build.ICloudError, match="MD5"):
        build.verify_cloud_copy(edf, before, "0" * 32)


def test_brctl_reports_failure_and_usage_output(tmp_path, monkeypatch):
    class Done:
        def __init__(self, returncode, out):
            self.returncode, self.stdout, self.stderr = returncode, out, ""

    monkeypatch.setattr(build.subprocess, "run", lambda *a, **k: Done(1, "boom"))
    with pytest.raises(build.ICloudError, match="boom"):
        build.brctl("download", tmp_path / "eeg1.edf")
    monkeypatch.setattr(build.subprocess, "run", lambda *a, **k: Done(0, "Usage: brctl <command>"))
    with pytest.raises(build.ICloudError, match="Usage"):
        build.brctl("evict", tmp_path / "eeg1.edf")


# ---- run order: features saved and checked before eviction ---------------------------

def _shard_parts(n=2):
    table = pd.DataFrame({"subject_id": 7, "window_index": range(n), "eligible": True})
    arrays = {"channel_feats": np.ones((n, 18, 58), np.float32), "channel_valid": np.ones((n, 18), bool),
              "spike": np.ones((n, 18, 10), np.float32)}
    return table, arrays


def test_shard_round_trip_writes_the_marker_last(tmp_path):
    table, arrays = _shard_parts()
    assert not build.shard_complete(tmp_path, 7)
    build.save_and_verify_shard(tmp_path, 7, table, arrays, {"subject_id": 7})
    assert build.shard_complete(tmp_path, 7)
    saved, loaded = build.load_shard(tmp_path, 7)
    assert len(saved) == 2 and loaded["spike"].shape == (2, 18, 10)
    assert json.loads((tmp_path / "eeg7.json").read_text()) == {"subject_id": 7}


def test_shard_with_wrong_shape_gets_no_marker(tmp_path):
    table, arrays = _shard_parts()
    arrays["spike"] = np.ones((2, 18, 9), np.float32)
    with pytest.raises(ValueError, match="shapes"):
        build.save_and_verify_shard(tmp_path, 7, table, arrays, {})
    assert not build.shard_complete(tmp_path, 7)


class _Args:
    n_jobs, restore_timeout = 1, 1.0


def _run(tmp_path, monkeypatch, order, pilot=False, save=None):
    path = tmp_path / "eeg7.edf"
    path.write_bytes(_edf_bytes())
    args = _Args()
    args.raw_dir, args.shard_dir = tmp_path, tmp_path / "shards"
    table, arrays = _shard_parts()
    monkeypatch.setattr(build, "file_state", lambda p: _state(p, dataless=True))
    monkeypatch.setattr(build, "restore", lambda p, t: order.append("restore") or 1.0)
    monkeypatch.setattr(build, "verify_restored", lambda p, b, m: order.append("verify") or "abc")
    monkeypatch.setattr(build, "compute_recording", lambda s, j, bench: order.append("compute") or (table, arrays, {}))
    monkeypatch.setattr(build, "save_and_verify_shard", save or (lambda *a: order.append("save")))
    monkeypatch.setattr(build, "shard_paths", lambda d, s: {})
    monkeypatch.setattr(build, "shard_complete", lambda d, s: False)
    monkeypatch.setattr(build, "evict", lambda p, b: order.append("evict") or 0.1)
    monkeypatch.setattr(build, "verify_cloud_copy", lambda p, b, m, t: order.append("cloud_check") or {})
    return build.run_recording(7, args, None, pilot)


def test_recording_steps_run_in_the_required_order(tmp_path, monkeypatch):
    order = []
    _run(tmp_path, monkeypatch, order)
    assert order == ["restore", "verify", "compute", "save", "evict"]


def test_pilot_also_tests_the_cloud_copy(tmp_path, monkeypatch):
    order = []
    _run(tmp_path, monkeypatch, order, pilot=True)
    assert order[-2:] == ["evict", "cloud_check"]


def test_a_failed_save_means_no_eviction(tmp_path, monkeypatch):
    order = []

    def failing_save(*a):
        raise ValueError("disk problem")

    with pytest.raises(ValueError, match="disk problem"):
        _run(tmp_path, monkeypatch, order, save=failing_save)
    assert "evict" not in order


def test_pilot_is_only_the_two_approved_recordings():
    assert sorted(build.PILOT_SUBJECTS) == [13, 16]
