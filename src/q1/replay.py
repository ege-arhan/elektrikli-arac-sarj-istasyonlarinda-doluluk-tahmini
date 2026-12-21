"""Earlier-year check of table support. No use of the 2025 period for tuning."""
import argparse

import numpy as np
import pandas as pd

from src.q1 import study, support
from src.q1.local_start import table_predictions, contrasts

PAIRS = [('wb', 'cw'), ('cw', 'cl'), ('wb', 'lb'), ('lb', 'cl')]
OUT = study.OUT


def evaluate(panel, year):
    y = panel.targets[60]
    x = panel.x
    n = len(panel.times)
    t = np.repeat(np.arange(n), len(y)//n)
    known = np.isfinite(x[:, 0]) & np.isfinite(y)
    common = np.isfinite(x).all(1) & known
    use = common & (t >= study.WIN)
    cell = np.nan_to_num(x[:, 0]*48 + x[:, 1] + x[:, 3]*24).astype(int)
    week = (t[use]-study.WIN)//168
    dates = panel.times[study.WIN::168]
    def total(v=None):
        return np.bincount(week, weights=v, minlength=len(dates))

    for label, train in [('common', common), ('own', known)]:
        initial = train & (t < study.WIN)
        cl, lb, lm = table_predictions(cell[initial], y[initial], cell[use])
        count, cw, wb = support.counts(t, cell, y, train, use, n, 168)
        # Independent fitting in each window checks the cumulative calculation.
        for j, (a, b, c) in enumerate(study.periods(n)):
            rows = train & (t >= a) & (t < b)
            test = week == j
            expected = table_predictions(cell[rows], y[rows], cell[use][test])
            for p, q in zip((cw, wb, count == 0), expected):
                np.testing.assert_allclose(p[test], q, rtol=0, atol=1e-13)
        wmiss = count == 0
        np.testing.assert_array_equal(cw[week == 0], cl[week == 0])
        np.testing.assert_array_equal(wb[week == 0], lb[week == 0])
        v = {k: (p-y[use])**2 for k,p in dict(cw=cw, cl=cl, wb=wb, lb=lb).items()}
        yield pd.DataFrame(dict(year=year, fit=label, block=np.arange(len(dates)),
            start_utc=dates.astype(str), n=total(), positive=total(y[use]).astype(int),
            lmiss=total(lm).astype(int), wmiss=total(wmiss).astype(int),
            wmiss_delta_sum=total(wmiss*(v['cw']-v['cl'])),
            **{key: total(loss) for key,loss in v.items()}))


def summarize(blocks):
    records = []
    for (year, fit), part in blocks.groupby(['year', 'fit']):
        results = contrasts(part, PAIRS).query("sample == 'all'").copy()
        results['year'], results['fit'] = year, fit
        results['wmiss'] = part.wmiss.sum()
        results['lmiss'] = part.lmiss.sum()
        results['affected_blocks'] = (part.wmiss > 0).sum()
        results['peak_wmiss'] = part.wmiss.max()
        results['wmiss_delta_sum'] = part.wmiss_delta_sum.sum()
        records.append(results)
    return pd.concat(records, ignore_index=True)


def audit():
    blocks = pd.read_csv(OUT/'replay_blocks.tsv', sep='\t')
    results = pd.read_csv(OUT/'replay.tsv', sep='\t')
    pd.testing.assert_frame_equal(results, summarize(blocks), atol=1e-12, rtol=1e-12, check_dtype=False)
    old = pd.read_csv(OUT/'local_blocks.tsv', sep='\t').query("network=='swiss'")
    current = blocks.query("year==2026 and fit=='common'")
    keys = ['n','positive','lmiss','wmiss','cw','cl','wb','lb','wmiss_delta_sum']
    np.testing.assert_allclose(old[keys], current[keys], atol=1e-10, rtol=1e-12)
    for _, g in blocks.groupby('year'):
        a, b = g.query("fit=='common'"), g.query("fit=='own'")
        np.testing.assert_array_equal(a[['n','positive']], b[['n','positive']])
        assert (a.wmiss.values >= b.wmiss.values).all()
    print('Checked', len(results), 'table contrasts, common test counts and original 2026 block totals.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audit', action='store_true')
    if not parser.parse_args().audit:
        data = pd.concat([b for year in (2025,2026) for b in evaluate(study.swiss(60,year),year)])
        data.to_csv(OUT/'replay_blocks.tsv', index=False, sep='\t', float_format='%.16g')
        summarize(data).to_csv(OUT/'replay.tsv', index=False, sep='\t', float_format='%.16g')
    audit()
