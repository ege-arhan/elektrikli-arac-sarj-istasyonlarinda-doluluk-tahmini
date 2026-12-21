"""Retrospective equal-information history and refit sensitivity on two networks."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

from src import split
from src.research.forecast import LEADS, PARAMS, caltech, palo_alto, panels, utc

WINDOWS = (7, 14, 30, 60, 90)
REFRESH = (0, 1, 7, 30)  # 0 means frozen at first scoring time
METHODS = ('table', 'logistic', 'xgb')
KEY = ['panel', 'minutes', 'history_days', 'refresh_days', 'model']
PADDING = (max(LEADS) - 1) // 60
WARM = 90 * 24 + PADDING
DAYS = 84
HOURS = DAYS * 24
STATE, WEEKEND, HOUR = np.indices((2, 2, 24)).reshape(3, -1)
TREE_X = np.column_stack((STATE, HOUR, WEEKEND))
LOGIT_X = csr_matrix(np.column_stack((STATE, WEEKEND, np.eye(24)[HOUR])))


def train_slice(t, days, minutes):
    """Precisely the last days*24 fully labeled hourly origins."""
    stop = t + 1 - (minutes + 59) // 60
    start = stop - days * 24
    if start < 0 or days <= 0 or minutes <= 0:
        raise ValueError('Invalid or insufficient history')
    return slice(start, stop)


def cumulative(cells, outcomes):
    """Prefix sums of counts by [cell, label] across all ports."""
    if cells.shape != outcomes.shape or cells.ndim != 2:
        raise ValueError('Expected matched (hour, port) arrays')
    counts = np.zeros((len(cells) + 1, 96, 2), dtype=np.int64)
    hours = np.arange(1, len(cells) + 1)[:, None]
    np.add.at(counts, (hours, cells, outcomes.astype(int)), 1)
    return counts.cumsum(axis=0)


def forecasts(counts):
    """One row per method, one prediction per possible input."""
    if counts.shape != (96, 2) or counts.min() < 0 or not counts.sum():
        raise ValueError('Invalid cell counts')
    table = (counts[:, 1] + 1) / (counts.sum(axis=1) + 2)
    cell, y = counts.nonzero()
    if y.min() == y.max():
        pooled = np.full(96, (counts[:, 1].sum() + 1) / (counts.sum() + 2))
        return np.stack([table, pooled, pooled]), True
    weights = counts[cell, y]
    # The sparse design avoids dense BLAS for the one-hot calendar matrix.
    model = LogisticRegression(C=1, solver='lbfgs', tol=1e-9, max_iter=500)
    model.fit(LOGIT_X[cell], y, sample_weight=weights)
    logit = model.predict_proba(LOGIT_X)[:, 1]
    tree = XGBClassifier(**{**PARAMS, 'n_jobs': 1})
    tree.fit(TREE_X[cell], y, sample_weight=weights)
    pred = np.stack([table, logit, tree.predict_proba(TREE_X)[:, 1]])
    if not np.isfinite(pred).all() or pred.min() < 0 or pred.max() > 1:
        raise ValueError('Invalid probabilities')
    return pred, False


def evaluate(panel):
    """Reuse each local fit on schedules with the same update boundary."""
    cells = panel.cells().reshape(len(panel.times), -1)
    ports = cells.shape[1]
    if len(cells) != WARM + HOURS:
        raise ValueError('Incomplete scoring period')
    weeks = panel.times[WARM::168]
    n = 168 * ports
    weekly, scores = [], []
    for minutes in LEADS:
        labels = panel.targets[minutes].reshape(cells.shape)
        sums = cumulative(cells, labels)
        outcome = labels[WARM:]
        positives = outcome.reshape(-1, n).sum(axis=1)
        for days in WINDOWS:
            fits, fallback = [], []
            for day in range(DAYS):
                span = train_slice(WARM + day * 24, days, minutes)
                counts = sums[span.stop] - sums[span.start]
                if counts.sum() != days * 24 * ports:
                    raise ValueError('Training denominator changed')
                pred, constant = forecasts(counts)
                fits.append(pred)
                fallback.append(constant)
            by_day = np.asarray(fits)
            for cadence in REFRESH:
                stride = cadence or DAYS
                day_index = np.arange(HOURS) // (24 * stride) * stride
                for j, name in enumerate(METHODS):
                    pred = by_day[day_index[:, None], j, cells[WARM:]]
                    sse = np.square(pred - outcome).reshape(-1, n).sum(axis=1)
                    key = dict(panel=panel.name, minutes=minutes, history_days=days,
                               refresh_days=cadence, model=name)
                    scores.append(dict(**key, n=HOURS * ports, positives=int(positives.sum()),
                                       fits=len(fits[::stride]),
                                       fallback_fits=sum(fallback[::stride]) if j else 0,
                                       brier=sse.sum() / (HOURS * ports)))
                    for week, total, pos in zip(weeks, sse, positives):
                        weekly.append(dict(**key, first_origin=str(week), n=n,
                                           positives=int(pos), sse=total))
        print(panel.name, minutes, 'minutes complete', flush=True)
    return pd.DataFrame(weekly), pd.DataFrame(scores)


def contrasts(scores):
    rows = []
    for (panel, minutes, model), data in scores.groupby(['panel', 'minutes', 'model']):
        bs = data.pivot(index='history_days', columns='refresh_days', values='brier')
        for factor, values in [('daily_minus_frozen', bs[1] - bs[0]),
                               ('90d_minus_7d', bs.loc[90] - bs.loc[7])]:
            for level, delta in values.items():
                rows.append(dict(panel=panel, minutes=minutes, model=model,
                                 contrast=factor, held_days=level, delta_brier=delta))
    return pd.DataFrame(rows)


def audit(weekly, scores):
    block = weekly.groupby(KEY)
    pooled = block[['n', 'positives', 'sse']].sum()
    agg = scores.set_index(KEY).sort_index()
    if not (block.first_origin.nunique() == 12).all() or not (block.size() == 12).all():
        raise ValueError('Expected 12 distinct weeks per configuration')
    if not pooled.index.equals(agg.index) or len(agg) != 480 or not agg.index.is_unique:
        raise ValueError('Grid incomplete')
    if not (scores.groupby(['panel', 'minutes'])[['n', 'positives']].nunique() == 1).all().all():
        raise ValueError('Inconsistent evaluation targets')
    np.testing.assert_array_equal(pooled[['n', 'positives']], agg[['n', 'positives']])
    np.testing.assert_allclose(pooled.sse / pooled.n, agg.brier, rtol=0, atol=1e-12)


def data_panels(palo):
    for name, start, frame in [('caltech', split.TEST_START, caltech()),
                               ('palo', utc('2020-03-01'), palo_alto(palo)[0])]:
        first = start - pd.Timedelta(hours=PADDING)
        end = first + pd.Timedelta(hours=WARM + HOURS - 1 + 6)
        panel, = panels(frame, name, [(name, first, end)], {})
        if panel.times[0] != first:
            raise ValueError('Missing history at sample start')
        yield panel



def diagnostics(panel):
    """Post-hoc numerical and split checks at the first one-hour refit only."""
    cells = panel.cells().reshape(len(panel.times), -1)
    labels = panel.targets[60].reshape(cells.shape)
    sums = cumulative(cells, labels)
    rows = []
    for days in WINDOWS:
        span = train_slice(WARM, days, 60)
        c = cells[span].ravel()
        y = labels[span].ravel().astype(int)
        compact, constant = forecasts(sums[span.stop] - sums[span.start])
        if constant:
            raise ValueError('Split audit requires a mixed-class sample')
        tree = XGBClassifier(**{**PARAMS, 'n_jobs': 1}).fit(TREE_X[c], y)
        counts = tree.get_booster().get_score(importance_type='weight')
        logit = LogisticRegression(C=1, solver='lbfgs', tol=1e-9, max_iter=500)
        logit.fit(LOGIT_X[c], y)
        prob = tree.predict_proba(TREE_X)[:, 1].astype(float)
        lr = logit.predict_proba(LOGIT_X)[:, 1]
        full_bs = np.mean((prob[cells[WARM:]] - labels[WARM:])**2)
        rows.append(dict(panel=panel.name, history_days=days, n_train=len(y),
                         train_occupied_origins=int((c >= 48).sum()), train_y=int(y.sum()),
                         state_splits=int(counts.get('f0', 0)), full_xgb_brier=full_bs,
                         max_abs_change_xgb=np.abs(prob - compact[2]).max(),
                         max_abs_change_logit=np.abs(lr - compact[1]).max()))
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--palo', type=Path, default=Path('reports/research/palo.zip'))
    parser.add_argument('--out', type=Path, default=Path('reports/q1'))
    parser.add_argument('--audit', action='store_true', help='Check saved grid without raw inputs')
    parser.add_argument('--diagnostics', action='store_true', help='Compare ten uncompressed one-hour fits')
    args = parser.parse_args()
    if args.audit:
        weekly, scores, diff = (pd.read_csv(args.out / f'grid_{name}.tsv', sep='\t')
                                for name in ('weekly', 'scores', 'contrasts'))
        audit(weekly, scores)
        pd.testing.assert_frame_equal(diff, contrasts(scores), atol=1e-12, rtol=0)
        print('480 scores, 5760 weekly rows and 216 paired point contrasts verified')
        return
    manifest = json.loads(Path('reports/research/manifest.json').read_text())
    for path in [args.palo, *sorted(Path('data/raw/acn').glob('caltech_*.json'))]:
        if hashlib.sha256(path.read_bytes()).hexdigest() != manifest['inputs'][path.name]:
            raise ValueError(f'Archive differs from the original analysis: {path.name}')
    if args.diagnostics:
        checks = pd.concat([diagnostics(panel) for panel in data_panels(args.palo)])
        args.out.mkdir(parents=True, exist_ok=True)
        checks.to_csv(args.out / 'grid_diagnostics.tsv', sep='\t', index=False, float_format='%.15g')
        return
    runs = [evaluate(p) for p in data_panels(args.palo)]
    weekly, scores = (pd.concat(parts, ignore_index=True) for parts in zip(*runs))
    audit(weekly, scores)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, data in [('weekly', weekly), ('scores', scores), ('contrasts', contrasts(scores))]:
        data.to_csv(args.out / f'grid_{name}.tsv', sep='\t', index=False, float_format='%.15g')


if __name__ == '__main__':
    main()
