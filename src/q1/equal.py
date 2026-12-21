"""Reviewer check: all known pairs, equal training rows, same three inputs."""
import argparse

import numpy as np
import pandas as pd

from src.q1 import study
from src.q1.local_start import contrasts
from src.q1.study import OUT

def scores(panel, year, age):
    x, y = panel.x, panel.targets[60]
    times = panel.times
    hour = np.repeat(np.arange(len(times)), len(y)//len(times))
    ok = np.isfinite(x[:,0]) & np.isfinite(y)
    eligible = np.isfinite(x).all(1) & ok
    cell = np.nan_to_num(x[:,0]*48+x[:,1]+x[:,3]*24).astype(int)
    for j, (a,b,c) in enumerate(study.periods(len(times))):
        use = eligible & (hour >= b) & (hour < c)
        fit = ok & (hour >= a) & (hour < b)
        record = dict(year=year, age=age, block=j, start=str(times[b]), fit_n=fit.sum(),
                      n=use.sum(), positive=int(y[use].sum()), sw=0., cw=0.)
        if use.any():
            assert np.unique(y[fit]).size == 2
            tree = study.fit_tree('sw', x[fit], y[fit].astype(int), x[use], [], study.SIMPLE)
            table = study.f.fit_table(cell[fit], y[fit])[cell[use]]
            record.update(sw=np.sum((tree-y[use])**2), cw=np.sum((table-y[use])**2))
        yield record


def summary(blocks):
    out = []
    for (year, age), frame in blocks.groupby(['year', 'age']):
        v = contrasts(frame, [('sw','cw')]).query("sample=='all'").copy()
        v['year'], v['age'] = year, age
        out.append(v)
    return pd.concat(out, ignore_index=True)


def audit():
    data = pd.read_csv(OUT/'equal_blocks.tsv', sep='\t')
    results = pd.read_csv(OUT/'equal.tsv', sep='\t')
    replay = pd.read_csv(OUT/'replay_blocks.tsv', sep='\t')
    support = pd.read_csv(OUT/'support.tsv', sep='\t')
    pd.testing.assert_frame_equal(summary(data), results, atol=1e-12, rtol=1e-12)
    for year in [2025,2026]:
        v = data.query("year==@year and age==60")
        ref = replay.query("year==@year and fit=='own'")
        np.testing.assert_allclose(v[['n','positive','cw']], ref[['n','positive','cw']], atol=1e-10)
    strict = results.query('age==30').iloc[0]
    old = support.query("panel=='swiss30' and ref=='cw' and fit=='own' and prior=='laplace'").iloc[0]
    assert strict.n == old.n
    np.testing.assert_allclose(strict.right_bs, old.ref_bs, atol=1e-12)
    print(results.to_string(index=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audit', action='store_true')
    if not parser.parse_args().audit:
        data = pd.DataFrame([v for year,age in [(2025,60),(2026,60),(2026,30)]
                             for v in scores(study.swiss(age,year),year,age)])
        data.to_csv(OUT/'equal_blocks.tsv', index=False, sep='\t', float_format='%.16g')
        summary(data).to_csv(OUT/'equal.tsv', index=False, sep='\t', float_format='%.16g')
    audit()
