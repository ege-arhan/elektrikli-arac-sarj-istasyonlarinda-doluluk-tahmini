"""Recompute one-hour contrasts with direct past-cell counts and bootstrap weights.

Run at the repository root after the two-site experiments. Local raw inputs are
required, unlike the audit of fixed-model and matched-refit weekly summaries.
"""
import numpy as np
import pandas as pd
import xgboost as xgb
from src import split
from .forecast import (OUT, PARAMS, REPS, SEED, caltech, fit_table, grid,
                       palo_alto, panels, utc)


def direct_probabilities(panel, frame):
    times = pd.date_range(panel.times[0] - pd.Timedelta(hours=720), panel.times[-1], freq='h')
    status = grid(frame, times)[::4]
    local = times.tz_convert('America/Los_Angeles')
    clock = local.hour.to_numpy() + 24 * (local.dayofweek.to_numpy() >= 5)
    estimate = []
    for t in range(720, len(times)):
        pick = np.flatnonzero(clock[t-720:t] == clock[t]) + t - 720
        now, future = status[pick], status[pick+1]
        empty = ((future & ~now).sum()+1) / ((~now).sum()+2)
        busy = ((future & now).sum()+1) / (now.sum()+2)
        estimate.append(np.where(status[t], busy, empty))
    return np.asarray(estimate).ravel()


def main():
    acn = caltech()
    train, test = panels(acn, 'ACN', [('train', split.TRAIN_START, split.TRAIN_END),
                                      ('caltech', split.TEST_START, split.TEST_END)], {})
    ext, _ = palo_alto(OUT/'palo.zip')
    palo, = panels(ext, 'PaloAlto', [('palo', utc('2020-03-01'), utc('2020-12-31 23:00'))], {})
    model = xgb.XGBClassifier(**PARAMS).fit(train.x, train.targets[60])
    table = fit_table(train.cells(), train.targets[60])
    data = pd.read_csv(OUT/'rolling.tsv', sep='\t')
    for panel, frame in [(test, acn), (palo, ext)]:
        ref = (direct_probabilities(panel, frame) - panel.targets[60])**2
        preds = {'xgb': model.predict_proba(panel.x)[:, 1].astype(float),
                 'persistence': panel.x[:, 0].astype(float), 'conditional': table[panel.cells()]}
        ix = np.repeat(np.arange(len(panel.times)), len(ref)//len(panel.times))
        rows = data.loc[data.panel == panel.name]
        assert len(rows) == 9 and not rows.duplicated(['cohort', 'model']).any()
        for row in rows.itertuples():
            mask = {'active30': panel.active, 'after720': ix >= 720, 'full': ix >= 0}[row.cohort]
            blocks = (ix[mask] - ix[mask].min())//168
            n = np.bincount(blocks)
            diff = (preds[row.model] - panel.targets[60])**2 - ref
            sums = np.bincount(blocks, weights=diff[mask])
            draws = np.random.default_rng(SEED).integers(0, len(n), (REPS, len(n)))
            weights = np.stack([np.bincount(j, minlength=len(n)) for j in draws])
            ci = np.percentile((weights*sums).sum(axis=1)/(weights@n), [2.5, 97.5])
            np.testing.assert_allclose([sums.sum()/n.sum(), *ci], [row.delta_brier, row.lo, row.hi],
                                       rtol=0, atol=1e-10)
        print(panel.name, '9/9 rolling contrasts and intervals verified')


if __name__ == '__main__':
    main()
