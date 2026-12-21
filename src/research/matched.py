"""Weekly local refits on matched one-hour histories, after a 720-hour warm-up."""
import argparse
import numpy as np
import pandas as pd
from pathlib import Path
import xgboost as xgb
from src import split
from .forecast import (panels, caltech, palo_alto, utc, fit_table,
                       SEED, REPS, PARAMS, OUT)


def rolling_blocks(n_hours):
    for t in range(720, n_hours, 168):
        yield slice(t - 720, t), slice(t, min(t + 168, n_hours))


def paired_refit(panel):
    n = len(panel.times)
    ports = len(panel.x)//n
    truth = panel.targets[60].reshape(n, ports)
    cells = panel.cells().reshape(n, ports)
    x = panel.x.reshape(n, ports, -1)
    rows = []
    for history, future in rolling_blocks(n):
        y = truth[history].ravel()
        if y.min() == y.max():
            raise ValueError('Weekly training requires both classes')
        xt = x[history].reshape(-1,x.shape[-1])
        xf = x[future].reshape(-1,x.shape[-1])
        xgb_prob = xgb.XGBClassifier(**PARAMS).fit(xt,y).predict_proba(xf)[:,1].astype(float)
        lookup_prob = fit_table(cells[history].ravel(),y)[cells[future].ravel()]
        observed = truth[future].ravel()
        rows.append(dict(panel=panel.name, first_origin=str(panel.times[future.start]),
                         train_n=len(y),train_pos=int(y.sum()),n=len(observed),
                         xgb_sse=np.sum((xgb_prob-observed)**2),
                         table_sse=np.sum((lookup_prob-observed)**2)))
    return pd.DataFrame(rows)


def contrast(blocks):
    n = blocks.n.to_numpy()
    d = (blocks.xgb_sse-blocks.table_sse).to_numpy()
    indices = np.random.default_rng(SEED).integers(0,len(n),(REPS,len(n)))
    lo,hi = np.quantile(d[indices].sum(axis=1)/n[indices].sum(axis=1),[.025,.975])
    return dict(panel=blocks.panel.iloc[0],n=n.sum(),blocks=len(n),
                xgb_brier=blocks.xgb_sse.sum()/n.sum(),table_brier=blocks.table_sse.sum()/n.sum(),
                delta_brier=d.sum()/n.sum(),lo=lo,hi=hi)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--palo',type=Path,required=True)
    parser.add_argument('--out',type=Path,default=OUT)
    args = parser.parse_args()
    test, = panels(caltech(),'ACN',[('caltech',split.TEST_START,split.TEST_END)],{})
    ext,_ = palo_alto(args.palo)
    palo, = panels(ext,'PaloAlto',[('palo',utc('2020-03-01'),utc('2020-12-31 23:00'))],{})
    blocks = [paired_refit(panel) for panel in (test,palo)]
    stats = pd.DataFrame([contrast(b) for b in blocks])
    print(stats.to_string(index=False))
    pd.concat(blocks).to_csv(args.out/'matched_blocks.tsv',sep='\t',index=False,float_format='%.12g')
    stats.to_csv(args.out/'matched.tsv',sep='\t',index=False,float_format='%.12g')


if __name__=='__main__':
    main()
