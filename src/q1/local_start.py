"""Post-hoc within-network weekly refresh vs a frozen first local fit."""
import argparse
import numpy as np
import pandas as pd

from src.q1 import study

SITES = ('caltech', 'palo', 'swiss')
PAIRS = [('xw', 'xl'), ('cw', 'cl'), ('xl', 'cl'), ('xw', 'cw'), ('xl', 'cw'), ('xw', 'cl')]


def table_predictions(train_cell, train_y, test_cell):
    """Laplace by cell, or Laplace by current state if that cell is unseen."""
    empty = np.bincount(train_cell, minlength=96)[test_cell] == 0
    prob = study.f.fit_table(train_cell, train_y)[test_cell]
    pooled = study.f.fit_table(train_cell // 48, train_y)[test_cell // 48]
    return prob, np.where(empty, pooled, prob), empty


def update_tables(hour, cell, y, n):
    """Use the shared training mask for both policies. Only the refit schedule changes."""
    t0 = hour < study.WIN
    cl, lb, lmiss = table_predictions(cell[t0], y[t0], cell[~t0])
    batches = []
    for a, b, c in study.periods(n):
        start, mid, stop = np.searchsorted(hour, [a, b, c])
        batches.append(table_predictions(cell[start:mid], y[start:mid], cell[mid:stop]))
    cw, wb, wmiss = [np.concatenate(parts) for parts in zip(*batches)]
    return dict(cl=cl, lb=lb, lmiss=lmiss, wb=wb, wmiss=wmiss, cw=cw)

def local_predictions(panel, archive):
    """Match study.predict exactly, including its completed one-hour training labels."""
    ports = len(panel.x) // len(panel.times)
    valid = np.isfinite(panel.x).all(1) & np.isfinite(panel.targets[60])
    hour = np.flatnonzero(valid) // ports
    x = panel.x[valid]
    y = panel.targets[60][valid].astype(int)
    cell = (x[:, 0]*48 + x[:, 3]*24 + x[:, 1]).astype(int)
    train = hour < study.WIN
    if len(np.unique(y[train])) != 2:
        raise ValueError('First local window needs two classes')
    p = {k: archive[k] for k in ('hour', 'y', 'xw', 'cw')}
    np.testing.assert_array_equal(hour[~train] - study.WIN, p['hour'])
    np.testing.assert_array_equal(y[~train], p['y'])
    np.testing.assert_array_equal(x[~train, 0], archive['now'])
    extra = update_tables(hour, cell, y, len(panel.times))
    np.testing.assert_array_equal(p['cw'], extra['cw'])
    p.update(extra)
    p['xl'] = study.fit_tree('xl', x[train], y[train], x[~train], [])
    first = p['hour'] < 168
    if not first.any():
        raise ValueError('First week has no common support')
    for left, right in PAIRS[:2] + [('wb', 'lb')]:
        np.testing.assert_array_equal(p[left][first], p[right][first])
    return p, int(train.sum()), int(y[train].sum())


def blocks(p, n_hours):
    week = p['hour'] // 168
    size = (n_hours + 167) // 168

    def total(data=None):
        return np.bincount(week, weights=data, minlength=size)

    losses = {key: total((p[key] - p['y'])**2) for key in ('xl', 'cl', 'xw', 'cw')}
    for key in ('wb', 'lb'):
        losses[key] = total((p[key] - p['y'])**2)
    for mask in ('lmiss', 'wmiss'):
        losses[mask] = total(p[mask]).astype(int)
    delta = (p['cw'] - p['y'])**2 - (p['cl'] - p['y'])**2
    losses['wmiss_delta_sum'] = total(p['wmiss'] * delta)
    return pd.DataFrame(dict(block=np.arange(size), n=total(),
                             positive=total(p['y']).astype(int), **losses))


def contrasts(table, pairs=PAIRS):
    rows = []
    for name, start in [('all', 0), ('after_week1', 1)]:
        t = table.iloc[start:]
        n = t.n.to_numpy()
        take = np.random.default_rng(213).integers(len(t), size=(5000, len(t)))
        den = n[take].sum(axis=1)
        if den.min() <= 0:
            raise ValueError('Empty resample')
        for left, right in pairs:
            d = (t[left] - t[right]).to_numpy()
            lo, hi = np.quantile(d[take].sum(axis=1)/den, [0.025, 0.975])
            rows.append(dict(sample=name, left=left, right=right, n=int(n.sum()),
                             left_bs=t[left].sum()/n.sum(), right_bs=t[right].sum()/n.sum(),
                             diff=d.sum()/n.sum(), lo=lo, hi=hi, wins=int((d < 0).sum()),
                             ties=int(((d == 0) & (n > 0)).sum()), blocks=len(n),
                             observed=int((n > 0).sum())))
    return pd.DataFrame(rows)


BACKOFF = [('wb', 'lb'), ('wb', 'cw'), ('lb', 'cl'), ('xl', 'wb'), ('xw', 'wb')]


def verify_blocks(site, table):
    reference = pd.read_csv(study.OUT / f'{site}_loss168.tsv', sep='\t')
    np.testing.assert_array_equal(table[['n', 'positive', 'block']], reference[['n', 'positive', 'block']])
    np.testing.assert_allclose(table[['xw', 'cw']], reference[['xw', 'cw']], rtol=1e-12, atol=1e-12)
    for left, right in PAIRS[:2] + [('wb', 'lb')]:
        np.testing.assert_equal(table[left].iloc[0], table[right].iloc[0])


def run():
    all_blocks, scores, backoff = [], [], []
    for site in SITES:
        panel = study.swiss(60) if site == 'swiss' else study.california(site)
        with np.load(study.LOCAL / f'{site}.npz') as z:
            p, n, pos = local_predictions(panel, z)
        table = blocks(p, len(panel.times) - study.WIN)
        verify_blocks(site, table)
        table.insert(0, 'network', site)
        table['week_start_utc'] = panel.times[study.WIN::168].astype(str)
        all_blocks.append(table)
        result = contrasts(table)
        result.insert(0, 'network', site)
        result['initial_fit_n'] = n
        result['initial_fit_positives'] = pos
        scores.append(result)
        sensitivity = contrasts(table, BACKOFF)
        sensitivity.insert(0, 'network', site)
        backoff.append(sensitivity)
    for name, frames in [('blocks', all_blocks), ('contrasts', scores), ('backoff', backoff)]:
        out = pd.concat(frames, ignore_index=True)
        out.to_csv(study.OUT / f'local_{name}.tsv', sep='\t', index=False, float_format='%.16g')


def audit():
    data = pd.read_csv(study.OUT / 'local_blocks.tsv', sep='\t')
    saved = pd.read_csv(study.OUT / 'local_contrasts.tsv', sep='\t')
    backoff = pd.read_csv(study.OUT / 'local_backoff.tsv', sep='\t')
    for site in SITES:
        table = data.query('network == @site')
        verify_blocks(site, table)
        scores = contrasts(table)
        expected = saved.query('network == @site')[scores.columns].reset_index(drop=True)
        pd.testing.assert_frame_equal(scores, expected, atol=1e-12, rtol=1e-12)
        res = contrasts(table, BACKOFF)
        expected = backoff.query('network == @site')[res.columns].reset_index(drop=True)
        pd.testing.assert_frame_equal(res, expected, atol=1e-12, rtol=1e-12)
    print('Verified initial ties, weekly losses and 66 paired intervals for three networks.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audit', action='store_true', help='Use only aggregate files')
    if not parser.parse_args().audit:
        run()
    audit()
