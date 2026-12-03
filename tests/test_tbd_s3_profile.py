import itertools

import numpy as np
import pandas as pd

from modeling.events import COUNT_COLUMNS, STRIDE_S, postprocess_grid, smooth_scores
from modeling.protocols import MAJORITY
from modeling.tbd_s3_profile import heldout_blind


def test_smoothing_ignores_later_windows():
    n = 20
    pred = pd.DataFrame({"subject_id": 1, "start_s": np.arange(n) * STRIDE_S, "eligible": True, "fold": 0,
                         "score": np.random.default_rng(0).normal(size=n)})
    later = pred.assign(score=np.where(pred.index >= 12, 99.0, pred.score))
    assert np.array_equal(smooth_scores(pred, 3).score[:12], smooth_scores(later, 3).score[:12])
    assert smooth_scores(pred, 3).score[5] == pred.score[3:6].mean()


def test_selection_is_blind_to_the_held_out_fold():
    rows = []
    for fold, cfg, thr in itertools.product(range(3), postprocess_grid(smoothing=(3,)), (0.3, 0.6, 0.9)):
        row = dict.fromkeys(COUNT_COLUMNS, 0)
        row.update(fold=fold, smooth=3, min_duration_s=cfg.min_duration_s, merge_gap_s=cfg.merge_gap_s, threshold=thr,
                   hours=10, n_events=10, n_detected=int(10 * (1 - thr)), n_false_alarms=int(30 * (1 - thr)) + fold)
        rows.append(row)
    assert heldout_blind(pd.DataFrame(rows), 1.0, MAJORITY)
