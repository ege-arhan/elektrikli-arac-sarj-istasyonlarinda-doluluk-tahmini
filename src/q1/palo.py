"""Palo Alto one-hour sensitivity to discordant sessions, common sample and crossed update policies.

Run from project root with python -m src.q1.palo. Inputs match reports/research/manifest.json.
Only aggregated outputs are written. The exclusion is a retrospective stress test.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from xgboost import XGBClassifier

from src import split
from src.research.forecast import (OUT, PARAMS, REPS, SEED, caltech, fit_table, palo_alto,
                                   panels, sha, utc)
from src.research.matched import rolling_blocks

WINDOW = 720
WEEK = 168
DURATION = 'Total Duration (hh:mm:ss)'
METHODS = ('xf', 'cf', 'ch', 'xw', 'cw')
PAIRS = (('xf', 'cf'), ('xf', 'ch'), ('xf', 'cw'), ('xw', 'ch'), ('xw', 'cw'),
         ('xw', 'xf'), ('cw', 'ch'), ('cw', 'cf'))


def flags(sessions, extra):
    """Use the source CSV row index retained by palo_alto, not its sorted row number."""
    data = extra.loc[sessions.index]
    elapsed = sessions.end - sessions.start
    duration = pd.to_timedelta(data[DURATION])
    if duration.isna().any():
        raise ValueError('Missing duration')
    gap = (elapsed - duration).dt.total_seconds().abs()
    offline = data['Ended By'].eq('Station Offline')
    discrepant = gap.gt(23 * 3600)
    marked = offline | discrepant
    near_days = (gap - (gap / 86400).round() * 86400).abs().le(60)
    qc = dict(sessions=len(sessions), offline=int(offline.sum()),
              discordant=int(discrepant.sum()), union=int(marked.sum()),
              within_minute_of_day_multiple=int((near_days & discrepant).sum()))
    return marked, qc


def known_rows(sessions, marked, times, window=WINDOW):
    """True iff [t-window+1, t+1] at hourly ticks on this port avoids flagged sessions."""
    hour = pd.Timedelta(hours=1)
    ticks = pd.date_range(times[0] - (window-1)*hour, times[-1]+hour, freq='h')
    ports = pd.Index(sessions.port.unique()).sort_values()
    unknown = np.zeros((len(ticks), len(ports)), dtype=bool)
    for s in sessions.loc[marked].itertuples():
        unknown[ticks.searchsorted(s.start):ticks.searchsorted(s.end), ports.get_loc(s.port)] = True
    # Prefix sums over inclusive endpoints. The extra last tick is the one-hour target.
    c = np.vstack([np.zeros(len(ports), dtype=int), unknown.cumsum(axis=0)])
    valid = c[window+1:] == c[:-window-1]
    if len(valid) != len(times):
        raise ValueError('Dates must be contiguous hourly origins')
    return valid, unknown[window:]


def hourly_probs(cells, y, valid, window=WINDOW):
    """At t use only known rows with origin t-window,...,t-1, target at most t."""
    rows, ports = np.nonzero(valid)
    bins = rows * 96 + cells[rows, ports]
    size = len(cells)*96

    def windows(weights):
        raw = np.bincount(bins, weights=weights, minlength=size).reshape(-1, 96)
        c = np.vstack([np.zeros(96), raw.cumsum(axis=0)])
        return c[window:-1] - c[:-window-1]

    count = windows(None)
    success = windows(y[rows, ports].astype(float))
    return np.take_along_axis((success+1)/(count+2), cells[window:], axis=1)


def fit(x, y):
    if y.min() == y.max():
        raise ValueError('Both classes required')
    return XGBClassifier(**dict(PARAMS, n_jobs=2)).fit(x, y)


def forecast(panel, fixed_tree, fixed_table, valid):
    """Populate forecasts only on eligible origin/port pairs. Earlier origins train local models."""
    shape = valid.shape
    x = panel.x.reshape(*shape, -1)
    y = panel.targets[60].reshape(shape)
    cells = panel.cells().reshape(shape)
    pred = {key: np.full(shape, np.nan) for key in METHODS}
    use = valid.copy()
    use[:WINDOW] = False
    pred['xf'][use] = fixed_tree.predict_proba(x[use])[:, 1]
    pred['cf'][use] = fixed_table[cells[use]]
    pred['ch'][use] = hourly_probs(cells, y, valid)[use[WINDOW:]]
    for past, future in rolling_blocks(len(panel.times)):
        rows, score = valid[past], valid[future]
        tree = fit(x[past][rows], y[past][rows])
        table = fit_table(cells[past][rows], y[past][rows])
        pred['xw'][future][score] = tree.predict_proba(x[future][score])[:, 1]
        pred['cw'][future][score] = table[cells[future][score]]
    if not all(np.isfinite(arr[use]).all() for arr in pred.values()):
        raise ValueError('Unscored eligible row')
    return pred


def blocks(panel, pred, train_mask, score_mask, scenario):
    y = panel.targets[60].reshape(score_mask.shape)
    rows = []
    for past, future in rolling_blocks(len(panel.times)):
        m = score_mask[future]
        observed = y[future][m]
        record = dict(scenario=scenario, first_origin=str(panel.times[future.start]),
                      hours=future.stop - future.start, train_n=train_mask[past].sum(),
                      train_pos=y[past][train_mask[past]].sum(),
                      n=m.sum(), positives=observed.sum())
        for key in METHODS:
            record[key] = np.sum((pred[key][future][m] - observed)**2)
        rows.append(record)
    return pd.DataFrame(rows)


def contrasts(weekly):
    result = []
    for name, weeks in weekly.groupby('scenario', sort=False):
        for width in (1, 2, 4):
            g = weeks[['n', 'positives', *METHODS]].groupby(np.arange(len(weeks)) // width).sum()
            draws = np.random.default_rng(SEED).integers(0, len(g), (REPS, len(g)))
            n = g.n.to_numpy()
            sample_n = n[draws].sum(axis=1)
            if not sample_n.all():
                raise ValueError('Empty resample')
            for a, b in PAIRS:
                d = (g[a]-g[b]).to_numpy()
                lo, hi = np.quantile(d[draws].sum(axis=1)/sample_n, [.025, .975])
                result.append(dict(scenario=name, hours=width*WEEK, blocks=len(g),
                                   n=n.sum(), positives=g.positives.sum(), a=a, b=b,
                                   brier_a=g[a].sum()/n.sum(), brier_b=g[b].sum()/n.sum(),
                                   delta=d.sum()/n.sum(), lo=lo, hi=hi,
                                   blocks_a_lower=(d<0).sum()))
    return pd.DataFrame(result)


def check_original(weekly, summary):
    """Require agreement with archived five scores, two intervals and weekly refit sums."""
    refit = pd.read_csv(OUT/'matched_blocks.tsv', sep='\t').query("panel=='palo'")
    assert weekly.first_origin.tolist() == refit.first_origin.tolist()
    np.testing.assert_allclose(weekly[['n', 'xw', 'cw']],
                               refit[['n', 'xgb_sse', 'table_sse']], rtol=1e-9)
    roll = pd.read_csv(OUT/'rolling.tsv', sep='\t').query(
        "panel=='palo' and cohort=='after720'").set_index('model')
    matched = pd.read_csv(OUT/'matched.tsv', sep='\t').query("panel=='palo'").iloc[0]
    score = weekly[list(METHODS)].sum().to_numpy() / weekly.n.sum()
    np.testing.assert_allclose(score, [roll.at['xgb', 'brier'], roll.at['conditional', 'brier'],
        roll.at['xgb', 'rolling_brier'], matched.xgb_brier, matched.table_brier],
        rtol=0, atol=1e-10)
    primary = summary.query("scenario=='recorded' and hours==168").set_index(['a', 'b'])
    for pair, reference in [(('xf', 'ch'), roll.loc['xgb']), (('xw', 'cw'), matched)]:
        np.testing.assert_allclose(primary.loc[pair, ['lo', 'hi']].to_numpy(float),
                                   reference[['lo', 'hi']].to_numpy(float), rtol=0, atol=1e-10)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--palo', type=Path, default=OUT/'palo.zip')
    parser.add_argument('--out', type=Path, default=Path('reports/q1'))
    args = parser.parse_args()
    inputs = json.loads((OUT/'manifest.json').read_text())['inputs']
    for key, digest in inputs.items():
        path = args.palo if key == 'palo.zip' else Path('data/raw/acn')/key
        if sha(path) != digest:
            raise ValueError(f'Expected original source file {key}')
    sessions, _ = palo_alto(args.palo)
    extra = pd.read_csv(args.palo, usecols=[DURATION, 'Ended By'], encoding='utf-8-sig')
    marked, qc = flags(sessions, extra)
    panel, = panels(sessions, 'PaloAlto', [('palo', utc('2020-03-01'), utc('2020-12-31 23:00'))], {})
    known, unknown_target = known_rows(sessions, marked, panel.times)
    start = sessions.loc[marked, 'start'].min()
    qc.update(overlap_target=int(unknown_target.sum()), dropped=int((~known[WINDOW:]).sum()),
              dropped_positives=int(panel.targets[60].reshape(known.shape)[WINDOW:][~known[WINDOW:]].sum()),
              marked_after_last_target=int((sessions.loc[marked, 'start'] > panel.times[-1]+pd.Timedelta('1h')).sum()),
              first_flag=str(start))
    if not panel.targets[60].reshape(known.shape)[unknown_target].all():
        raise ValueError('Unexpected port ordering')
    source, = panels(caltech(), 'ACN', [('train',split.TRAIN_START,split.TRAIN_END)], {})
    tree = fit(source.x, source.targets[60])
    table = fit_table(source.cells(), source.targets[60])
    all_rows = np.ones_like(known)
    raw = forecast(panel, tree, table, all_rows)
    clean = forecast(panel, tree, table, known)
    recorded = blocks(panel, raw, all_rows, all_rows, 'recorded')
    before = recorded.loc[(pd.to_datetime(recorded.first_origin) + pd.Timedelta('168h')) < start].copy()
    before['scenario'] = 'before_first_flag'
    weekly = pd.concat([recorded, blocks(panel, raw, all_rows, known, 'scoring_only'),
                        blocks(panel, clean, known, known, 'masked'), before], ignore_index=True)
    summary = contrasts(weekly)
    check_original(recorded, summary)
    print(qc)
    print(summary.query('hours == 168').to_string(index=False))
    args.out.mkdir(parents=True, exist_ok=True)
    for name, data in [('blocks', weekly), ('contrasts', summary)]:
        data.to_csv(args.out/f'palo_{name}.tsv', sep='\t', index=False, float_format='%.14g')
    (args.out/'palo_qc.json').write_text(json.dumps(qc, indent=2)+'\n')


if __name__ == '__main__':
    main()
