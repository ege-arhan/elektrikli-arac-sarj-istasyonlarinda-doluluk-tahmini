"""Multi-lead occupancy comparison. Run from repo root with python -m src.research.forecast."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import precision_recall_curve

from src.load_data import load_caltech_sessions
from src import split

OUT = Path('reports/research')
SEED = 213
REPS = 5000
LEADS = (15, 60, 180, 360)
PARAMS = dict(n_estimators=80, max_depth=4, learning_rate=.1, min_child_weight=10,
              tree_method='hist', objective='binary:logistic', n_jobs=3, random_state=SEED)
NAMES = ['persistence', 'conditional', 'xgb']


def utc(day):
    return pd.Timestamp(day, tz='UTC')


def caltech():
    raw = load_caltech_sessions()
    frame = raw[['stationID', 'connectionTime_utc', 'disconnectTime_utc']].copy()
    frame.columns = ['port', 'start', 'end']
    if frame.isna().any().any() or (frame.end <= frame.start).any():
        raise ValueError("Invalid ACN intervals")
    return frame


def palo_alto(path):
    df = pd.read_csv(path, usecols=['Start Date', 'End Date', 'Start Time Zone',
                                   'End Time Zone', 'EVSE ID', 'Port Number'], encoding='utf-8-sig')
    raw_n = len(df)
    for field in ('Start', 'End'):
        offset = df[field+' Time Zone'].map({'PDT': 7, 'PST': 8, 'UTC': 0})
        raw = df[field+' Date']
        dt = pd.to_datetime(raw, format='%m/%d/%Y %H:%M', errors='coerce')
        # Some legacy dates in the mirror are Excel serial numbers.
        dt = dt.fillna(pd.to_datetime(pd.to_numeric(raw[dt.isna()]), unit='D', origin='1899-12-30'))
        df[field.lower()] = dt.dt.tz_localize('UTC') + pd.to_timedelta(offset, unit='h')
    if df[['start', 'end']].isna().any().any():
        raise ValueError("Unexpected Palo Alto time zone")
    df = df[(df.end > utc('2020-01-01')) & (df.start < utc('2021-01-01'))].copy()
    if df[['EVSE ID', 'Port Number']].isna().any().any():
        raise ValueError("Missing port identifier")
    df['port'] = df['EVSE ID'].astype(int).astype(str) + '/' + df['Port Number'].astype(str)
    invalid = int((df.end <= df.start).sum())
    df = df.loc[df.end > df.start].sort_values('start')
    existing = df.loc[df.start < utc('2020-03-01'), 'port'].unique()
    n = len(df)
    df = df.loc[df.port.isin(existing)]
    overlaps = (df.start < df.groupby('port').end.transform(lambda s: s.cummax().shift())).sum()
    return df[['port', 'start', 'end']], dict(raw_rows=raw_n, nonpositive_rows_in_window=invalid,
        valid_in_window=n, unseen_excluded=n-len(df), overlaps=int(overlaps))


def grid(df, hours):
    """Union of [start,end) sessions at the 15-minute ticks starting from hours[0]."""
    ticks = pd.date_range(hours[0], hours[-1], freq='15min')
    ports = pd.Index(df.port.unique()).sort_values()
    events = np.zeros((len(ticks)+1, len(ports)), dtype=np.int32)
    cols = ports.get_indexer(df.port)
    np.add.at(events, (ticks.searchsorted(df.start), cols), 1)
    np.add.at(events, (ticks.searchsorted(df.end), cols), -1)
    return np.cumsum(events[:-1], axis=0, dtype='int32') > 0


def features(hours, hour_state):
    local = hours.tz_convert('America/Los_Angeles')
    now = hour_state.astype('float32')
    cal = [np.broadcast_to(v.to_numpy()[:, None], now.shape)
           for v in (local.hour, local.dayofweek, (local.dayofweek // 5))]
    frame = pd.DataFrame(now)
    past = [frame.shift(k).to_numpy() for k in (1, 2, 3, 6, 24, 168)]
    means = [frame.rolling(k, min_periods=1).mean().to_numpy() for k in (6, 24, 168, 720)]
    active = means[-1] > 0
    matrix = np.stack([now, *cal, *past, *means], axis=-1).astype('float32')
    return matrix, active


@dataclass
class Panel:
    name: str
    times: pd.DatetimeIndex
    x: np.ndarray
    targets: dict
    active: np.ndarray

    def cells(self):
        return (self.x[:, 0]*48 + self.x[:, 3]*24 + self.x[:, 1]).astype(int)


def panels(df, name, periods, meta):
    hours = pd.date_range(df.start.min().floor('h'), df.end.max().ceil('h'), freq='h', inclusive='left')
    state = grid(df, hours)
    matrix, active = features(hours, state[::4])
    meta[name] = dict(rows=len(df), ports=state.shape[1], first=str(hours.min()), last=str(hours.max()),
                      ports_seen_before_test=int(df.loc[df.start < periods[-1][1], 'port'].nunique()))
    output = []
    for key, first, last in periods:
        idx = np.flatnonzero((hours >= first) & (hours + pd.Timedelta(hours=6) <= min(hours[-1],last)))
        idx = idx[idx >= 168]
        if not len(idx) or np.any(np.diff(idx) != 1):
            raise ValueError('Need contiguous hourly panel')
        x = matrix[idx].reshape(-1, matrix.shape[-1])
        if not np.isfinite(x).all():
            raise ValueError('Incomplete lag features')
        y = {m: state[idx*4 + m//15].ravel() for m in LEADS}
        output.append(Panel(key, hours[idx], x, y, active[idx].ravel()))
        meta[key] = dict(first_origin=str(hours[idx[0]]), last_origin=str(hours[idx[-1]]),
                         hours=len(idx), n=len(x), y_sum={m:int(t.sum()) for m,t in y.items()})
    return output


def fit_table(cells, y):
    count = np.bincount(cells, minlength=96)
    return (np.bincount(cells, weights=y, minlength=96)+1) / (count+2)


def threshold(y, prob):
    p,r,t = precision_recall_curve(y, prob)
    return t[np.argmax((2*p*r / np.maximum(p+r, 1.e-15))[:-1])]


def evaluate(panel, m, pred, cuts, outputs):
    truth = panel.targets[m]
    err = (pred - truth[:, None])**2
    block = np.repeat(np.arange(len(panel.times)) // 168, len(truth)//len(panel.times))
    for cohort, mask in [('full', np.ones(len(truth), dtype=bool)), ('active30', panel.active)]:
        key = dict(panel=panel.name, minutes=m, cohort=cohort)
        y = truth[mask]
        losses = err[mask]
        n = len(y)
        for j, method in enumerate(NAMES):
            fitted = pred[mask,j] >= cuts[j]
            tp = int(np.sum(y & fitted))
            outputs['scores'].append(dict(**key, model=method, n=n, positives=int(y.sum()),
                threshold=cuts[j], brier=losses[:, j].mean(), f1=2*tp/(fitted.sum()+y.sum()),
                tp=tp, fp=int(fitted.sum()-tp), fn=int(y.sum()-tp)))
        for now in [0,1]:
            for later in [0,1]:
                select = (pred[mask,0] == now) & (y == later)
                totals = losses[select].sum(axis=0)
                outputs['transitions'].append(dict(**key, state=now, target=later, n=int(select.sum()),
                                                   **dict(zip(NAMES, totals))))
        # Include empty weeks in draws to preserve the common temporal grid.
        b = block[mask]
        nb = block[-1]+1
        counts = np.bincount(b, minlength=nb)
        totals = np.stack([np.bincount(b, weights=v, minlength=nb) for v in losses.T], axis=1)
        for i in range(nb):
            outputs['weekly'].append(dict(**key, week=i, n=counts[i], **dict(zip(NAMES,totals[i]))))
        draws = np.random.default_rng(SEED).integers(0, nb, (REPS, nb))
        denom = counts[draws].sum(axis=1)
        if (denom == 0).any():
            raise ValueError("Undefined bootstrap replicate")
        for candidate, ref in ((2,0),(2,1),(1,0)):
            d = totals[:,candidate] - totals[:,ref]
            samples = d[draws].sum(axis=1)/denom
            lo,hi = np.quantile(samples,[.025,.975])
            outputs['differences'].append(dict(**key, model=NAMES[candidate], reference=NAMES[ref],
                delta_brier=d.sum()/n, lo=lo, hi=hi, blocks=nb))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--palo', type=Path, help='Optional local ZIP from the Palo Alto public mirror')
    parser.add_argument('--out', type=Path, default=OUT)
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    meta = dict(seed=SEED,reps=REPS,xgboost=xgb.__version__,params=PARAMS,
                inputs={p.name:sha(p) for p in sorted(Path('data/raw/acn').glob('caltech*.json'))},
                source_sha256=sha(Path(__file__)))
    train, val, test = panels(caltech(), 'ACN', [
        ('train',split.TRAIN_START,split.TRAIN_END), ('validation',split.VAL_START,split.VAL_END),
        ('caltech',split.TEST_START,split.TEST_END)],meta)
    tests = [test]
    if args.palo:
        frame, meta['palo_qc'] = palo_alto(args.palo)
        meta['inputs'][args.palo.name] = sha(args.palo)
        tests += panels(frame, 'PaloAlto', [
            ('palo',utc('2020-03-01'),utc('2020-12-31 23:00'))],meta)
    print(meta,flush=True)
    out = {k:[] for k in ('scores','differences','transitions','weekly')}
    for m in LEADS:
        tree = xgb.XGBClassifier(**PARAMS).fit(train.x, train.targets[m])
        table = fit_table(train.cells(), train.targets[m])
        cuts = np.array([.5, threshold(val.targets[m],table[val.cells()]),
                         threshold(val.targets[m],tree.predict_proba(val.x)[:,1])])
        for panel in tests:
            pred = np.column_stack([panel.x[:,0], table[panel.cells()], tree.predict_proba(panel.x)[:,1]])
            evaluate(panel,m,pred,cuts,out)
        print('Finished',m,'minutes',flush=True)
    for key,rows in out.items():
        pd.DataFrame(rows).to_csv(args.out/(key+'.tsv'),sep='\t',index=False,float_format='%.12g')
    (args.out/'manifest.json').write_text(json.dumps(meta,indent=2)+'\n')


if __name__ == '__main__':
    main()
