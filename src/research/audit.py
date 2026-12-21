"""Reconstruct the published measures from cohort and block aggregates without raw data."""
from pathlib import Path
import argparse
import hashlib
import json

import numpy as np
import pandas as pd


def audit(folder):
    meta = json.loads((folder/'manifest.json').read_text())
    digest = hashlib.sha256(Path(__file__).with_name('forecast.py').read_bytes()).hexdigest()
    if digest != meta['source_sha256']:
        raise ValueError("The archived forecast program has changed since the run")
    key = ['panel', 'minutes', 'cohort']
    def read(name):
        return pd.read_csv(folder/(name+'.tsv'),sep='\t').set_index(key).sort_index()
    scores, transitions, weekly, differences = map(read, (
        'scores', 'transitions', 'weekly', 'differences'))
    check = np.testing.assert_allclose
    for index, group in scores.groupby(level=key):
        state = transitions.loc[index]
        week = weekly.loc[index]
        n = state.n.sum()
        changes = state.loc[state.state!=state.target, 'n'].sum()
        check(n,week.n.sum())
        check(changes,state.persistence.sum())
        for row in group.itertuples():
            check(row.n,n)
            check(row.positives,state.loc[state.target==1,'n'].sum())
            check(row.brier, state[row.model].sum()/n, atol=1e-11)
            check(row.brier, week[row.model].sum()/n, atol=1e-11)
            check(row.f1, 2*row.tp/(2*row.tp+row.fp+row.fn), atol=1e-11)
        # Convert draws to block multiplicities. Independent of the experiment's
        # row-indexed summation, including partial blocks and unequal cohort counts.
        generator = np.random.default_rng(meta['seed'])
        weights = np.array([np.bincount(d, minlength=len(week)) for d in
                            generator.integers(len(week), size=(meta['reps'], len(week)))])
        denominators = weights @ week.n.to_numpy()
        for row in differences.loc[index].itertuples():
            diff = (week[row.model]-week[row.reference]).to_numpy()
            check(diff.sum()/n, row.delta_brier, atol=1e-11)
            estimates = (weights * diff).sum(axis=1)/denominators
            check(np.percentile(estimates,[2.5,97.5]), [row.lo,row.hi], atol=1e-11)
    print(f'Checked {len(scores)} score rows and {len(differences)} paired intervals')
    if (folder/'rolling.tsv').exists():
        rolling = pd.read_csv(folder/'rolling.tsv',sep='\t')
        check(rolling.brier-rolling.rolling_brier,rolling.delta_brier,atol=1e-11)
        print(f'Checked {len(rolling)} adaptive differences (point estimates only)')


    if (folder/'matched.tsv').exists():
        stats = pd.read_csv(folder/'matched.tsv',sep='\t')
        blocks = pd.read_csv(folder/'matched_blocks.tsv',sep='\t')
        for row in stats.itertuples():
            group = blocks[blocks.panel==row.panel]
            assert len(group)==row.blocks and group.n.sum()==row.n
            check(group.xgb_sse.sum()/row.n,row.xgb_brier)
            check(group.table_sse.sum()/row.n,row.table_brier)
            check(row.xgb_brier-row.table_brier,row.delta_brier,atol=1e-11)
            gen = np.random.default_rng(meta['seed'])
            w = np.array([np.bincount(d,minlength=len(group)) for d in
                          gen.integers(len(group),size=(meta['reps'],len(group)))])
            d = (group.xgb_sse-group.table_sse).to_numpy()
            values = (w*d).sum(axis=1)/(w @ group.n.to_numpy())
            check(np.percentile(values,[2.5,97.5]),[row.lo,row.hi],atol=1e-11)
        print(f'Checked {len(stats)} matched refit intervals')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=Path('reports/research'))
    audit(parser.parse_args().out)
