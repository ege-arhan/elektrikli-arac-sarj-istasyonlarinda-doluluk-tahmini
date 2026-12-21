"""One-hour secondary diagnostics from the common post-warm-up forecast rows."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

SITES = ('caltech', 'palo', 'swiss')
MODELS = ('now', 'cf', 'xf', 'rh', 'cw', 'xw', 'sf', 'sw', 'lw')
RATIOS = (1, 2, 5, 10)
BLOCK, SEED, REPS = 168, 213, 5000


def calibration(y, p):
    """Return diagnostics and all ten reliability bins, including empty bins."""
    edges = np.arange(11) / 10
    cell = np.searchsorted(edges[1:-1], p, side='right')
    n = np.bincount(cell, minlength=10)
    w = n / len(y)
    def means(x):
        return np.bincount(cell, weights=x, minlength=10) / np.maximum(n, 1)
    prob, obs = means(p), means(y)
    prevalence = y.mean()
    brier = np.mean((p-y)**2)
    grouped = np.mean((prob[cell]-y)**2)
    unc = prevalence * (1-prevalence)
    rel = w @ (prob-obs)**2
    res = w @ (obs-prevalence)**2
    np.testing.assert_allclose(grouped, rel-res+unc, rtol=0, atol=1e-11)
    stats = dict(n=len(y), positives=int(y.sum()), prevalence=prevalence, brier=brier,
                 ece=w @ abs(prob-obs), reliability=rel, resolution=res, uncertainty=unc,
                 binned_brier=grouped, residual=brier-grouped)
    bins = [dict(left=edges[k], right=edges[k+1], n=int(n[k]),
                 mean_prediction=prob[k] if n[k] else None,
                 observed=obs[k] if n[k] else None) for k in range(10)]
    return stats, bins


def costs(y, p, ratio):
    """Unit cost for a false occupied call, ratio for a false free call."""
    occupied = p >= 1 / (1 + ratio)
    fp = occupied & (y == 0)
    fn = ~occupied & (y == 1)
    return fp.astype(int) + ratio * fn, int(fp.sum()), int(fn.sum())


def paired(delta_sum, counts):
    """Resample complete weeks together across methods, keeping partial weeks."""
    k = len(counts)
    idx = np.random.default_rng(SEED).integers(0, k, size=(REPS, k))
    den = counts[idx].sum(axis=1)
    if np.any(den == 0):
        raise ValueError('Bootstrap replicate has no eligible observations')
    lo, hi = np.quantile(delta_sum[idx].sum(axis=1)/den, [.025, .975])
    return dict(blocks=k, delta=delta_sum.sum()/counts.sum(), lo=lo, hi=hi)


def analyze(site, arrays, out):
    d = {key: np.asarray(arrays[key], dtype=float) for key in ('hour', 'y', *MODELS)}
    hour, y, now = d['hour'], d['y'], d['now']
    if y.ndim != 1 or not y.size or any(v.shape != y.shape or not np.isfinite(v).all()
                                      for v in d.values()):
        raise ValueError('Nonfinite or misaligned forecast rows')
    if np.any(hour < 0) or np.any(hour != np.floor(hour)):
        raise ValueError('Invalid elapsed hours')
    if any(not np.isin(x, (0, 1)).all() for x in (y, now)):
        raise ValueError('Non-binary state or target')
    if any(np.any((d[m] < 0) | (d[m] > 1)) for m in MODELS):
        raise ValueError('Invalid probability')
    weeks = hour.astype(int) // BLOCK
    nb = weeks.max() + 1
    pair = (2*now + y).astype(int)
    pair_n = np.bincount(pair, minlength=4)
    for model in MODELS:
        sse = np.bincount(pair, weights=(d[model]-y)**2, minlength=4)
        for i in range(4):
            out['endpoints'].append(dict(panel=site, model=model, state=i//2, target=i%2,
                n=pair_n[i], total_n=len(y), sse=sse[i], contribution=sse[i]/len(y),
                brier=sse[i]/pair_n[i] if pair_n[i] else None))
    for cohort, selected in [('full', np.ones(len(y), bool)), ('free', now == 0)]:
        key = dict(panel=site, cohort=cohort)
        obs, block = y[selected], weeks[selected]
        if not len(obs):
            raise ValueError('No initially free observations')
        counts = np.bincount(block, minlength=nb)
        sums = {}
        for model in MODELS:
            p = d[model][selected]
            stats, bins = calibration(obs, p)
            out['calibration'].append(dict(**key, model=model, **stats))
            out['bins'].extend(dict(**key, model=model, **b) for b in bins)
            for ratio in RATIOS:
                loss, fp, fn = costs(obs, p, ratio)
                out['costs'].append(dict(**key, model=model, ratio=ratio, n=len(obs),
                    fp=fp, fn=fn, threshold=1/(1+ratio), cost=loss.mean()))
                if model in ('xw', 'cw', 'rh'):
                    sums[model, ratio] = np.bincount(block, weights=loss, minlength=nb)
        for ratio in RATIOS:
            for j, n in enumerate(counts):
                out['weekly'].append(dict(**key, ratio=ratio, week=j, n=n,
                    **{m: int(sums[m, ratio][j]) for m in ('xw','cw','rh')}))
            for ref in ('cw', 'rh'):
                contrast = paired(sums['xw', ratio] - sums[ref, ratio], counts)
                out['contrasts'].append(dict(**key, model='xw', reference=ref,
                                             ratio=ratio, n=len(obs), **contrast))


def results():
    return {k: [] for k in ('calibration', 'bins', 'endpoints', 'costs', 'weekly', 'contrasts')}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', type=Path, default=Path('data/processed/q1'))
    parser.add_argument('--out', type=Path, default=Path('reports/q1'))
    args = parser.parse_args()
    out = results()
    for site in SITES:
        with np.load(args.inputs/f'{site}.npz', allow_pickle=False) as z:
            analyze(site, z, out)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, rows in out.items():
        pd.DataFrame(rows).to_csv(args.out/f'metrics_{name}.tsv', sep='\t', index=False,
                                  float_format='%.14g', na_rep='NA')
        print(name, len(rows))


if __name__ == '__main__':
    main()
