import numpy as np
import pandas as pd
import pytest

from modeling.events import PostProcessing
from modeling.phase1_froc import protocol_timelines
from modeling.phase1_patients import bootstrap_ci
from modeling.phase1_short_seizures import OUTCOMES, event_outcomes, outcome
from modeling.phase1_summary import md_table
from modeling.protocols import MAJORITY


def _ann(n_seconds, **marks):
    ann = np.zeros((3, n_seconds))
    for e, spans in marks.items():
        for a, b in spans:
            ann["ABC".index(e), a:b] = 1
    return ann


def _pred(scores, subject_id=1, fold=0):
    """12 s windows every 6 s. Window k scores seconds [6k + 6, 6k + 12) (window 0: [0, 12))."""
    start = np.arange(len(scores)) * 6.0
    return pd.DataFrame({"subject_id": subject_id, "start_s": start, "end_s": start + 12.0, "label": 0,
                         "eligible": True, "score": np.asarray(scores, float), "fold": fold})


def _outcome_of(scores, cfg, threshold=0.5, event=(30, 36)):
    """Outcome of the single 2-of-3 event `event` when fold 0 uses (cfg, threshold)."""
    ann = _ann(len(scores) * 6 + 6, A=[event], B=[event])
    timelines, events = protocol_timelines(_pred(scores), {1: ann}, MAJORITY, {1, cfg.smooth})
    ev = event_outcomes(timelines, events, {0: (cfg, threshold)})
    assert len(ev) == 1
    return ev.outcome.iloc[0]


# ---- short-seizure outcomes -------------------------------------------------------

def test_outcome_order():
    got = outcome(detected=[True, False, False, False, False], smooth_peak=[1, 0.6, 0.4, 0.4, 0.1],
                  raw_peak=[1, 0.6, 0.6, 0.45, 0.1], threshold=0.5, raw_peak_pct=[1, 1, 1, 0.95, 0.5])
    assert list(got) == list(OUTCOMES)


@pytest.mark.parametrize("event_score, cfg, expected", [
    (0.9, PostProcessing(), "detected"),
    (0.9, PostProcessing(1, 12, 0), "removed by min duration"),   # one window: 6 flagged seconds < 12
    (0.9, PostProcessing(3, 0, 0), "lost to smoothing"),          # mean of 3 windows: (0.9 + 0.1 + 0.1) / 3
    (0.45, PostProcessing(), "high, below threshold"),            # above every background second, below 0.5
    (0.1, PostProcessing(), "low score"),                          # background level
])
def test_event_outcomes_on_constructed_timelines(event_score, cfg, expected):
    scores = np.full(30, 0.1)
    scores[4] = event_score                                       # window 4 scores seconds [30, 36)
    assert _outcome_of(scores, cfg) == expected


# ---- patient bootstrap ------------------------------------------------------------

def test_bootstrap_resamples_whole_patients_and_is_deterministic():
    p = pd.DataFrame({"n_detected": [10, 0], "n_events": [10, 10], "n_false_alarms_protocol": [0, 4],
                      "hours_protocol": [1.0, 1.0]})
    a, b = bootstrap_ci(p, n_boot=500, seed=0), bootstrap_ci(p, n_boot=500, seed=0)
    assert a == b
    # resampling patients (not events) can only give pooled sensitivity 0, 0.5 or 1
    assert a["sensitivity_ci_low"] == 0.0 and a["sensitivity_ci_high"] == 1.0
    assert a["fa_per_h_ci_low"] == 0.0 and a["fa_per_h_ci_high"] == 4.0


# ---- latency ----------------------------------------------------------------------

def test_md_table_formats_numbers_and_nan():
    t = md_table(pd.DataFrame({"a": ["x"], "b": [0.12345], "c": [np.nan], "d": [3]}))
    assert t.splitlines() == ["| a | b | c | d |", "|---|---|---|---|", "| x | 0.123 |  | 3 |"]
