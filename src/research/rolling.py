"""Exploratory one-hour rolling lookup. Run after forecast.py with both datasets."""
from pathlib import Path
import json
import argparse
import numpy as np
import pandas as pd
import xgboost as xgb
from src import split
from .forecast import (grid, caltech, palo_alto, utc, panels, fit_table,
                       sha, SEED, PARAMS, REPS, OUT)


def updated_cells(hours, state):
    """For origin t return smoothed probabilities estimated from (s,s+1), t-720 <= s < t."""
    local = hours.tz_convert('America/Los_Angeles')
    calendar = np.asarray(local.hour + 24*(local.dayofweek // 5))[:,None]
    codes = calendar + 48*state.astype(int)
    n = len(hours)
    counts = np.zeros((n,96),dtype=int)
    success = np.zeros_like(counts)
    row = np.arange(1,n)[:,None]
    np.add.at(counts,(row,codes[:-1]),1)
    np.add.at(success,(row,codes[:-1]),state[1:])
    counts = counts.cumsum(axis=0)
    success = success.cumsum(axis=0)
    table = (1 + success[720:] - success[:-720])/(2 + counts[720:] - counts[:-720])
    return np.take_along_axis(table,codes[720:],axis=1)


def compare(test,frame,tree,table):
    hours = pd.date_range(test.times[0]-pd.Timedelta(hours=720),test.times[-1],freq='h')
    state = grid(frame,hours)[::4]
    np.testing.assert_array_equal(state[720:].ravel(),test.x[:,0])
    rolling = updated_cells(hours,state).ravel()
    predictions = dict(xgb=tree.predict_proba(test.x)[:,1].astype(float),
                       conditional=table[test.cells()],persistence=test.x[:,0].astype(float),
                       rolling=rolling)
    index = np.repeat(np.arange(len(test.times)),state.shape[1])
    y = test.targets[60]
    rows = []
    for cohort,mask in [('full',index>=0),('active30',test.active),('after720',index>=720)]:
        b = (index[mask]-index[mask].min())//168
        counts = np.bincount(b)
        samples = np.random.default_rng(SEED).integers(0,len(counts),(REPS,len(counts)))
        denom = counts[samples].sum(axis=1)
        base = np.bincount(b,weights=(rolling[mask]-y[mask])**2)
        for model,pred in predictions.items():
            if model == 'rolling':
                continue
            loss = np.bincount(b,weights=(pred[mask]-y[mask])**2)
            d = loss - base
            lo,hi = np.quantile(d[samples].sum(axis=1)/denom,[.025,.975])
            rows.append(dict(panel=test.name,cohort=cohort,model=model,n=len(b),
                             brier=loss.sum()/len(b), rolling_brier=base.sum()/len(b),
                             delta_brier=d.sum()/len(b),lo=lo,hi=hi,blocks=len(counts)))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--palo', type=Path, required=True)
    parser.add_argument('--out', type=Path, default=OUT)
    args = parser.parse_args()
    manifest = json.loads((args.out/'manifest.json').read_text())
    if sha(args.palo) != manifest['inputs'][args.palo.name]:
        raise ValueError('External dataset differs from primary run')
    acn = caltech()
    ext,_ = palo_alto(args.palo)
    train,test = panels(acn, 'ACN', [('train',split.TRAIN_START,split.TRAIN_END),
                          ('caltech',split.TEST_START,split.TEST_END)],{})
    palo, = panels(ext,'PaloAlto',[('palo',utc('2020-03-01'),utc('2020-12-31 23:00'))],{})
    tree = xgb.XGBClassifier(**PARAMS).fit(train.x,train.targets[60])
    table = fit_table(train.cells(),train.targets[60])
    check = pd.DataFrame(compare(test,acn,tree,table)+compare(palo,ext,tree,table))
    scores = pd.read_csv(args.out/'scores.tsv',sep='\t').query('minutes==60')
    merged = check.merge(scores,on=['model','panel','cohort'],validate='1:1')
    assert len(merged)==12
    np.testing.assert_allclose(merged.brier_x,merged.brier_y,atol=1e-11,rtol=0)
    check.to_csv(args.out/'rolling.tsv',sep='\t',index=False,float_format='%.12g')
    print(check.to_string(index=False))


if __name__ == '__main__':
    main()
