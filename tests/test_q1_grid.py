"""Small checks of temporal ordering and count compression for the grid."""
import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

from src.q1.grid import LOGIT_X, TREE_X, PARAMS, WARM, cumulative, forecasts, train_slice
from src.research.forecast import fit_table


@pytest.mark.parametrize('minutes', [15, 60, 180, 360])
def test_grid_no_future_label(minutes):
    span = train_slice(WARM, 90, minutes)
    assert span.start >= 0
    assert span.stop - span.start == 90 * 24
    assert (span.stop - 1) * 60 + minutes <= WARM * 60 < span.stop * 60 + minutes


def test_prefix_and_unseen_cell():
    c = np.array([[0, 1], [2, 2], [95, 3], [6, 5]])
    y = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=bool)
    acc = cumulative(c, y)
    prob, flag = forecasts(acc[3] - acc[1])
    assert not flag
    assert prob[0, 3] == pytest.approx(2/3)
    assert prob[0, 6] == 0.5
    np.testing.assert_allclose(prob[0], fit_table(c[1:3].ravel(), y[1:3].ravel()))


def test_empty_and_constant_histories():
    with pytest.raises(ValueError):
        train_slice(10, 7, 60)
    counts = np.zeros((96, 2), dtype=int)
    with pytest.raises(ValueError):
        forecasts(counts)
    counts[0, 0] = 8
    pred, flag = forecasts(counts)
    assert flag
    np.testing.assert_allclose(pred[1:], 0.1)


def test_compression_on_fixed_fixture():
    state, hour, weekend = TREE_X.T
    np.testing.assert_array_equal(state*48 + weekend*24 + hour, np.arange(96))
    rng = np.random.default_rng(49)
    counts = rng.integers(3, 60, size=(96, 2))
    counts[:, 1] += state * 80
    prob, flag = forecasts(counts)
    assert not flag
    cell, y = np.divmod(np.repeat(np.arange(192), counts.ravel()), 2)
    lr = LogisticRegression(C=1, solver='lbfgs', tol=1e-9, max_iter=500)
    model = XGBClassifier(**{**PARAMS, 'n_jobs': 1})
    for j, (clf, features) in enumerate([(lr, LOGIT_X), (model, TREE_X)], 1):
        full = clf.fit(features[cell], y).predict_proba(features)[:, 1]
        np.testing.assert_allclose(prob[j], full, atol=1e-6, rtol=0)
