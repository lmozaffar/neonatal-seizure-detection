import subprocess

import numpy as np
import pytest

from modeling.common import REPO_ROOT
from modeling.lgbm_channels import ESTHER_PARAMS, ESTHER_REF, esther_params_from_git, lightgbm
from modeling.models import predict_scores
from modeling.phase2_features import fit_predict_channels


def _has_ref() -> bool:
    return subprocess.run(["git", "rev-parse", "--verify", "--quiet", ESTHER_REF], cwd=REPO_ROOT,
                          capture_output=True).returncode == 0


@pytest.mark.skipif(not _has_ref(), reason=f"{ESTHER_REF} not fetched")
def test_params_equal_esthers_source():
    assert esther_params_from_git() == ESTHER_PARAMS


def test_row_and_column_subsampling_are_set():
    m = lightgbm().named_steps["model"]
    assert m.subsample == 0.8 and m.subsample_freq == 1 and m.colsample_bytree == 0.8   # bagging needs freq > 0


def test_per_channel_path_with_lightgbm():
    rng = np.random.default_rng(0)
    n, c, k = 400, 3, 5
    features = rng.normal(size=(n, c, k)).astype(np.float32)
    labels = np.where(features[:, :, 0] > 1.0, 1, 0).astype(np.int8)
    labels[:5] = -1                                                   # excluded rows
    valid = rng.random((n, c)) > 0.1
    folds = np.repeat(np.arange(4), n // 4)
    trainable = np.ones(n, bool)
    eligible = np.ones(n, bool)
    fold, out, _, n_rows = fit_predict_channels(features, labels, valid, folds, trainable, eligible, 0,
                                                factory=lambda: lightgbm(n_estimators=10, min_child_samples=5, n_jobs=1))
    assert fold == 0 and out.shape == (n // 4, c)
    assert np.isnan(out[~valid[folds == 0]]).all() and np.isfinite(out[valid[folds == 0]]).all()
    assert ((out[np.isfinite(out)] >= 0) & (out[np.isfinite(out)] <= 1)).all()
    assert n_rows == int(((labels >= 0) & valid & (folds != 0)[:, None]).sum())


def test_imputation_inside_pipeline():
    X = np.array([[0.0, np.nan], [1.0, 2.0], [2.0, 1.0], [3.0, np.nan]] * 25)
    y = np.array([0, 1, 0, 1] * 25)
    model = lightgbm(n_estimators=5, min_child_samples=2, n_jobs=1).fit(X, y)
    assert np.isfinite(predict_scores(model, X)).all()
