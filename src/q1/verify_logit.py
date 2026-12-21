"""Check weekly logistic predictions without dense BLAS matrix multiplication.

Reuses the original panel builders and masks, then independently fits penalized
binary log loss with SciPy. This isolates numerical errors from data errors.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, log_expit

from src.q1.study import california, swiss

SITES = ('caltech', 'palo', 'swiss', 'swiss30')


def design(rows):
    """Use indexed reference-coded calendar offsets and eleven real inputs."""
    return (np.ascontiguousarray(rows[:, [0, *range(4, 14)]].T, dtype=np.float64),
            rows[:, 1].astype(int), rows[:, 2].astype(int))


def score(beta, design_rows):
    continuous, hour, day = design_rows
    signal = np.einsum('i,ij->j', beta[:11], continuous, optimize=False)
    return (signal + np.r_[0., beta[11:34]][hour]
            + np.r_[0., beta[34:40]][day] + beta[-1])


def objective(beta, train, signs):
    """Average log loss plus squared coefficient norm / (2 N), C=1."""
    continuous, hour, day = train
    margin = signs * score(beta, train)
    gradient = -signs * expit(-margin)
    grad = np.empty(41)
    grad[:11] = np.einsum('j,ij->i', gradient, continuous, optimize=False)
    grad[11:34] = np.bincount(hour, weights=gradient, minlength=24)[1:]
    grad[34:40] = np.bincount(day, weights=gradient, minlength=7)[1:]
    grad[-1] = gradient.sum()
    grad[:-1] += beta[:-1]
    loss = -log_expit(margin).sum() + .5 * (beta[:-1]**2).sum()
    return loss / len(signs), grad / len(signs)


def predict(train_x, y, test_x, tol=1e-4):
    fit = minimize(objective, np.zeros(41), args=(design(train_x), 2.0*y - 1),
                   jac=True, method='L-BFGS-B',
                   options={'gtol': tol, 'ftol': 64*np.finfo(float).eps,
                            'maxls': 50, 'maxiter': 1000})
    if not fit.success or not np.isfinite(fit.x).all():
        raise ArithmeticError(fit.message)
    return expit(score(fit.x, design(test_x))), np.max(abs(fit.jac))


def check(site):
    panel = (swiss(30 if site == 'swiss30' else 60)
             if site.startswith('swiss') else california(site))
    n = len(panel.times)
    ports = len(panel.x)//n
    valid = np.isfinite(panel.x).all(axis=1) & np.isfinite(panel.targets[60])
    t = np.flatnonzero(valid)//ports
    x = panel.x[valid]
    y = panel.targets[60][valid].astype(float)
    with np.load(Path('data/processed/q1')/f'{site}.npz') as arrays:
        original = arrays['lw']
        np.testing.assert_array_equal(arrays['hour'], t[t>=720]-720)
        np.testing.assert_array_equal(arrays['y'], y[t>=720])
        np.testing.assert_array_equal(arrays['now'], x[t>=720, 0])
    estimates, gradients = [], []
    for start in range(720, n, 168):
        fit_rows = (t >= start-720) & (t < start)
        test = (t >= start) & (t < start+168)
        if not np.any(test):
            continue
        pred, gmax = predict(x[fit_rows], y[fit_rows], x[test])
        estimates.append(pred)
        gradients.append(gmax)
    predicted = np.concatenate(estimates)
    if not np.isfinite(predicted).all() or not np.isfinite(original).all():
        raise ArithmeticError('Nonfinite prediction')
    err = np.abs(predicted - original)
    orig_bs = np.mean((original - y[t>=720])**2)
    new_bs = np.mean((predicted - y[t>=720])**2)
    return dict(site=site, n=len(original), blocks=len(gradients),
                first_sklearn=original[0], first_scipy=predicted[0],
                max_abs=err.max(), mean_abs=err.mean(), max_gradient=max(gradients),
                sklearn_bs=orig_bs, scipy_bs=new_bs, delta_bs=new_bs-orig_bs)


if __name__ == '__main__':
    summary = []
    for site in SITES:
        result = check(site)
        print(result, flush=True)
        summary.append(result)
    pd.DataFrame(summary).to_csv('reports/q1/logit_check.tsv', sep='\t',
                                 index=False, float_format='%.15g')
