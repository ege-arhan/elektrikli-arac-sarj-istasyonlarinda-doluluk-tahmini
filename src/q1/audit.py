"""Reconstruct one-hour estimates from published aggregate tables without fitting models.

Run from the project root with python -m src.q1.audit. No archive, network
access or individual forecast files are needed. Uses the protocol draw stream
and block multiplicities instead of indexing the observations in each draw.
"""
from functools import lru_cache
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path('reports/q1')
SITES = ('caltech', 'palo', 'swiss', 'swiss30')
MODELS = ('now', 'cf', 'xf', 'rh', 'cw', 'xw', 'sf', 'sw', 'lw')
RATIOS = (1, 2, 5, 10)
WIDTHS = (24, 168, 336, 672)
PAIRS = ('xf-cf xf-rh xf-cw xw-cw xw-rh xw-xf cw-rh sw-cw sf-cf sf-rh '
         'xw-sw xw-lw lw-cw xw-now').split()
EXTRA = 'no_calendar no_lags no_means no_history j17 j213 j431'.split()


def read(name):
    return pd.read_csv(ROOT / (name+'.tsv'), sep='\t')


def check(observed, expected, label):
    # Allow for decimal rounding in the exported sums. NaNs cannot pass.
    np.testing.assert_allclose(np.asarray(observed, dtype=float), expected,
                               rtol=2e-11, atol=1e-11, equal_nan=False, err_msg=str(label))


def require(condition, label):
    if not condition:
        raise ValueError(str(label))


@lru_cache(maxsize=4)
def frequencies(size):
    draws = np.random.default_rng(213).integers(size, size=(5000, size))
    return np.array([np.bincount(row, minlength=size) for row in draws])


def interval(row, n, sums, field='delta'):
    n, sums = np.asarray(n, dtype=float), np.asarray(sums, dtype=float)
    weights = frequencies(len(n))
    den = np.einsum('ij,j->i', weights, n)
    require((den > 0).all(), 'Empty bootstrap draw')
    values = np.einsum('ij,j->i', weights, sums) / den
    check([row.n, row[field] if isinstance(row, pd.Series) else getattr(row, field), row.lo, row.hi],
          [sum(n), sum(sums)/sum(n), *np.percentile(values, [2.5, 97.5])], row)


def combine(df, width):
    return df.groupby(np.arange(len(df)) // width).sum(numeric_only=True)


def study():
    weekly, count = {}, 0
    for site in SITES:
        saved = read(site+'_diff')
        expected = PAIRS + ([] if site=='swiss30' else [k+'-xw' for k in EXTRA])
        require(set(saved.network)=={site} and set(saved.hours)==set(WIDTHS), site)
        daily = read(site+'_loss24')
        for hours in WIDTHS:
            loss = read(f'{site}_loss{hours}')
            check(loss.block, np.arange(len(loss)), site)
            require(loss.n.ge(loss.positive).all() and loss.positive.ge(0).all(), site)
            if hours == 168:
                weekly[site] = loss
            cols = daily.columns.drop('block')
            check(loss[cols], combine(daily, hours//24)[cols].to_numpy(), (site, hours))
            set_of_pairs = saved[saved.hours==hours]
            require(sorted(set_of_pairs.left+'-'+set_of_pairs.right)==sorted(expected), site)
            for r in set_of_pairs.itertuples():
                a, b = loss[r.left], loss[r.right]
                interval(r, loss.n, a-b, 'diff')
                check([r.left_bs, r.right_bs, r.win, r.observed_blocks],
                      [a.sum()/r.n, b.sum()/r.n, (a<b).sum(), (loss.n>0).sum()], r)
                count += 1
    print(f'Study: {count} paired differences and intervals, {len(weekly)} panels, four block lengths')
    return weekly


def metrics(weekly):
    keys = ['panel', 'cohort', 'model']
    cal = read('metrics_calibration').set_index(keys, verify_integrity=True)
    bins = read('metrics_bins').groupby(keys)
    ends = read('metrics_endpoints').groupby(['panel','model'])
    costs = read('metrics_costs').set_index(keys+['ratio'], verify_integrity=True)
    groups = read('metrics_weekly').groupby(['panel','cohort','ratio'])
    contrasts = read('metrics_contrasts').set_index(keys+['ratio','reference'], verify_integrity=True)
    require((len(cal),len(bins),len(ends),len(costs),len(groups),len(contrasts)) ==
            (54,54,27,216,24,48), 'Metric table sizes')
    for panel, model in product(SITES[:3], MODELS):
        base = weekly[panel]
        e = ends.get_group((panel,model)).sort_values(['state','target'])
        check(2*e.state+e.target, np.arange(4), model)
        check(e.total_n, base.n.sum(), model)
        check(e.n, ends.get_group((panel,'now')).sort_values(['state','target']).n.to_numpy(), model)
        check(e.sse.sum(), base[model].sum(), model)
        check(e.contribution, (e.sse/e.total_n).to_numpy(), model)
        check(e.brier, (e.sse/e.n).to_numpy(), model)
        for cohort in ('full','free'):
            key = (panel,cohort,model)
            r = cal.loc[key]
            ep = e if cohort=='full' else e[e.state==0]
            n, positive = ep.n.sum(), (ep.target*ep.n).sum()
            bs = ep.sse.sum()/n
            check([r.n, r.positives, r.brier], [n,positive,bs], key)
            if cohort=='full':
                check([n,positive], [base.n.sum(),base.positive.sum()], key)
            z = bins.get_group(key).sort_values('left')
            check(z.left, np.arange(10)/10, key)
            check(z.right, np.arange(1,11)/10, key)
            z = z[z.n>0]
            f, o, p = z.mean_prediction, z.observed, positive/n
            require(((z.left-1e-12 <= f) & (f <= z.right+1e-12) & o.between(0,1)).all(), key)
            check([z.n.sum(), (o*z.n).sum()], [n,positive], key)
            weight = z.n/n
            binned = sum(weight*((1-o)*f**2 + o*(1-f)**2))
            check([r.prevalence,r.ece,r.reliability,r.resolution,r.uncertainty,
                   r.binned_brier,r.residual,r.reliability-r.resolution+r.uncertainty],
                  [p,sum(weight*abs(f-o)),sum(weight*(f-o)**2),sum(weight*(o-p)**2),
                   p*(1-p),binned,bs-binned,binned], key)
            for ratio in RATIOS:
                c = costs.loc[key+(ratio,)]
                require(0<=c.fp<=n-positive and 0<=c.fn<=positive, key)
                check([c.n,c.threshold,c.cost], [n,1/(1+ratio),(c.fp+ratio*c.fn)/n], key)
    for (panel, cohort, ratio), g in groups:
        g = g.sort_values('week')
        check(g.week, np.arange(len(weekly[panel])), panel)
        if cohort=='full':
            check(g.n, weekly[panel].n.to_numpy(), panel)
        for m in ('xw','cw','rh'):
            c = costs.loc[(panel,cohort,m,ratio)]
            check([g.n.sum(),g[m].sum()], [c.n,c.fp+ratio*c.fn], m)
        for ref in ('cw','rh'):
            r = contrasts.loc[(panel,cohort,'xw',ratio,ref)]
            check(r.blocks, len(g), ref)
            interval(r, g.n, g.xw-g[ref])
    print('Metrics: 54 calibration profiles, 540 bins, 108 endpoint rows, 216 cost identities, '
          '48 paired cost differences and intervals')
    return contrasts


def support(weekly, metric_pairs):
    keys = ['panel','fit','prior','ref']
    for kind, field, levels in [('support','tree',('xf','xw','sw')),
                                ('support_costs','ratio',RATIOS)]:
        scores = read(kind).set_index(keys+[field], verify_integrity=True)
        block_file = 'support_blocks' if field=='tree' else 'support_cost_blocks'
        groups = read(block_file).groupby(keys+[field])
        require(len(groups)==len(scores)==16*len(levels), kind)
        for key in product(SITES[2:], ('common','own'), ('laplace','backoff'), ('rh','cw'), levels):
            panel, fit, prior, ref, compare = key
            r = scores.loc[key]
            g = groups.get_group(key).sort_values('week')
            base = weekly[panel]
            check(g.week, np.arange(len(base)), key)
            common = (fit,prior)==('common','laplace')
            if field=='tree':
                check(g.n, base.n.to_numpy(), key)
                check(r.ref_bs+r.delta, base[compare].sum()/base.n.sum(), key)
                require(0<=r.unsupported<=r.n, key)
                if common:
                    # Check at the precision of the exported loss sums, before cancellation.
                    check(g.delta_sum.to_numpy()+base[ref].to_numpy(), base[compare].to_numpy(), key)
                interval(r, g.n, g.delta_sum)
            else:
                check(r['diff'], r.xw-r.table, key)
                if common and panel=='swiss':
                    a = metric_pairs.loc[(panel,'free','xw',compare,ref)]
                    check([r.n,r['diff'],r.lo,r.hi], [a.n,a.delta,a.lo,a.hi], key)
                interval(r, g.n, g.delta_sum, 'diff')
        print(f'{kind}: {len(scores)} paired differences and intervals')


def sensitivity(weekly):
    weeks = read('palo_blocks')
    contrasts = read('palo_contrasts')
    require(len(contrasts)==96 and not contrasts.duplicated(['scenario','hours','a','b']).any(),
            'Palo contrasts')
    fields = ['n','positives','xf','cf','ch','xw','cw']
    recorded = weeks[weeks.scenario=='recorded']
    check(recorded[fields], weekly['palo'][['n','positive','xf','cf','rh','xw','cw']].to_numpy(),
          'Palo vs main cohort')
    for scenario, g in weeks.groupby('scenario'):
        if scenario=='before_first_flag':
            check(g[fields], recorded[fields].iloc[:len(g)].to_numpy(), scenario)
        for hours in (168,336,672):
            w = combine(g, hours//168)
            sub = contrasts[(contrasts.scenario==scenario)&(contrasts.hours==hours)]
            require(len(sub)==8, scenario)
            for r in sub.itertuples():
                a, b = w[r.a], w[r.b]
                interval(r, w.n, a-b)
                check([r.blocks,r.positives,r.brier_a,r.brier_b,r.blocks_a_lower],
                      [len(w),w.positives.sum(),a.sum()/r.n,b.sum()/r.n,(a<b).sum()], r)
    print('Palo Alto: 96 sensitivity differences and intervals')
    local = read('local_blocks')
    saved = read('local_contrasts')
    require(len(saved)==36 and not saved.duplicated(['network','sample','left','right']).any(),
            'Local contrasts')
    for site in SITES[:3]:
        w = local[local.network==site].sort_values('block')
        fields = ['block','n','positive','xw','cw']
        check(w[fields], weekly[site][fields].to_numpy(), site)
        check(w[['xl','cl']].iloc[0], w[['xw','cw']].iloc[0].to_numpy(), site)
        for sample, drop in [('all',0),('after_week1',1)]:
            b = w.iloc[drop:]
            entries = saved[(saved.network==site)&(saved['sample']==sample)]
            require(len(entries)==6, (site,sample))
            for r in entries.itertuples():
                left, right = b[r.left], b[r.right]
                interval(r,b.n,left-right,'diff')
                check([r.left_bs,r.right_bs,r.blocks,r.wins,r.observed,r.ties],
                      [left.sum()/r.n,right.sum()/r.n,len(b),(left<right).sum(),
                       (b.n>0).sum(),((left==right)&(b.n>0)).sum()],r)
    print('Local start: 36 paired differences and intervals')


if __name__ == '__main__':
    weekly = study()
    metric_pairs = metrics(weekly)
    sensitivity(weekly)
    support(weekly, metric_pairs)
    print('Aggregate consistency only. Source labels, training, forecasts, fit timings and '
          'support counts require the source data. For the separate grid use python -m src.q1.grid --audit.')
