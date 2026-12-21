"""One-hour comparison on shared rows. Run from the checkout root."""
from __future__ import annotations
import argparse
from pathlib import Path
from time import perf_counter
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits
from xgboost import XGBClassifier
from src import split
from src.research import forecast as f

OUT = Path('reports/q1')
LOCAL = Path('data/processed/q1')
WIN = 720
SIMPLE = [0,1,3]
BASE = ['xf','sf','cf','rh','cw','xw','sw','lw','now']
EXTRA = ['no_calendar','no_lags','no_means','no_history','j17','j213','j431']
PAIRS = [('xf','cf'),('xf','rh'),('xf','cw'),('xw','cw'),('xw','rh'),
         ('xw','xf'),('cw','rh'),('sw','cw'),('sf','cf'),('sf','rh'),
         ('xw','sw'),('xw','lw'),('lw','cw'),('xw','now')]

def california(site):
    if site == 'caltech':
        return f.panels(f.caltech(), 'ACN',[(site,split.TEST_START,split.TEST_END)],{})[0]
    frame,_=f.palo_alto(Path('reports/research/palo.zip'))
    return f.panels(frame,'PA',[(site,f.utc('2020-03-01'),f.utc('2020-12-31 23:00'))],{})[0]

def swiss(age_limit,year=2026):
    suffix = "" if year==2026 else f"_{year}"
    with np.load(f'data/raw/swiss/panel{suffix}.npz') as z:
        state=z['state'].astype(np.float32)
        state[~(z['age']<=age_limit)] = np.nan
        h=pd.to_datetime(z['hours'],unit='s',utc=True)
    assert h.equals(pd.date_range(f'{year}-01-01',f'{year}-10-31 23:00',freq='h',tz='UTC'))
    # Wall clock for features only. Durations are measured on the original UTC grid.
    tz=h.tz_convert('Europe/Zurich')
    data=pd.DataFrame(state)
    calendar=[np.broadcast_to(v.to_numpy()[:,None],state.shape)
              for v in (tz.hour,tz.dayofweek,tz.dayofweek//5)]
    past=[data.shift(k).to_numpy() for k in (1,2,3,6,24,168)]
    means=[data.rolling(k,min_periods=1).mean().to_numpy() for k in (6,24,168,720)]
    a=h.get_loc(f'{year}-03-01 00:00')
    x=np.stack([state,*calendar,*past,*means],axis=-1).astype('f4')
    return f.Panel('swiss',h[a:-6],x[a:-6].reshape(-1,14),{60:state[a+1:-5].ravel()},means[-1][a:-6].ravel()>0)

def rolling(hour,cell,y,n,window=WIN):
    """Per-cell sums of past observations, not including the current origin."""
    out=[]
    for weight in (None,y):
        cnt=np.bincount(hour*96+cell,weights=weight,minlength=n*96).reshape(n,96)
        sums=np.vstack([np.zeros((1,96)),np.cumsum(cnt,axis=0)])
        out.append(sums[hour,cell]-sums[np.maximum(hour-window,0),cell])
    return (out[1]+1)/(out[0]+2)

def periods(n,window=WIN,step=168):
    for h in range(window,n,step):
        yield h-window,h,min(h+step,n)

def timed(times,key,fit,predict,n,m):
    a=perf_counter()
    model=fit()
    b=perf_counter()
    p=predict(model)
    c=perf_counter()
    times.append((key,n,m,b-a,c-b))
    return p

def fit_tree(key,x,y,z,times,cols=None,seed=None):
    args={**f.PARAMS,'n_jobs':2}
    if seed is not None:
        args.update(random_state=seed,subsample=0.8,colsample_bytree=0.8)
    if cols is not None:
        x,z=x[:,cols],z[:,cols]
    return timed(times,key,lambda:XGBClassifier(**args).fit(x,y),
                 lambda model:model.predict_proba(z)[:,1].astype(float),len(x),len(z))

def log_design(x):
    # Dummy-coded calendar, first hour and weekday as reference. Weekend already determined by weekday.
    return np.column_stack([x[:,0],np.eye(24)[x[:,1].astype(int),1:],
                            np.eye(7)[x[:,2].astype(int),1:],x[:,4:]])

def predict(panel,train,extra):
    n=len(panel.times)
    ports=len(panel.x)//n
    valid=np.isfinite(panel.x).all(1)&np.isfinite(panel.targets[60])
    index=np.flatnonzero(valid)
    hour=index//ports
    y=panel.targets[60][valid].astype(int)
    x=panel.x[valid]
    cell=(x[:,0]*48+x[:,3]*24+x[:,1]).astype(int)
    ev=hour>=WIN
    times=[]
    pred=dict(hour=hour[ev]-WIN,y=y[ev],now=x[ev,0].astype(float))
    pred['rh']=rolling(hour,cell,y,n)[ev]
    src_y=train.targets[60].astype(int)
    pred['cf']=f.fit_table(train.cells(),src_y)[cell[ev]]
    for k,c in [('xf',None),('sf',SIMPLE)]:
        pred[k]=fit_tree(k,train.x,src_y,x[ev],times,c)
    local=['xw','sw','cw','lw']+(EXTRA if extra else [])
    segments={k:[] for k in local}
    for a,b,c in periods(n):
        first,mid,end=np.searchsorted(hour,[a,b,c])
        if mid==end:continue
        t,u=slice(first,mid),slice(mid,end)
        if len(np.unique(y[t]))!=2:raise ValueError('Need two classes for local fits')
        segments['cw'].append(timed(times,'cw',lambda:f.fit_table(cell[t],y[t]),
                                       lambda m:m[cell[u]],mid-first,end-mid))
        for key in ['xw','sw']+(EXTRA if extra else []):
            subset={'sw':SIMPLE,'no_calendar':[0,*range(4,14)],'no_lags':[0,1,2,3,10,11,12,13],
                    'no_means':list(range(10)),'no_history':list(range(4))}.get(key)
            seed=int(key[1:]) if key.startswith('j') else None
            segments[key].append(fit_tree(key,x[t],y[t],x[u],times,subset,seed))
        segments['lw'].append(timed(times,'lw',
               lambda:LogisticRegression(max_iter=1000,solver='lbfgs',C=1).fit(log_design(x[t]),y[t]),
               lambda m:m.predict_proba(log_design(x[u]))[:,1],mid-first,end-mid))
    pred.update({key:np.concatenate(v) for key,v in segments.items()})
    for k,v in pred.items():
        assert len(v)==sum(ev) and np.isfinite(v).all()
        if k!='hour':assert v.min()>=0 and v.max()<=1
    print(panel.name,n,ports,len(pred['y']),sum(pred['y']),flush=True)
    return pred,pd.DataFrame(times,columns=['model','fit_rows','predict_rows','fit_s','predict_s'])

def summarize(p,n,site):
    out=[]
    models=[k for k in p if k not in ('hour','y')]
    for length in [24,168,336,672]:
        blocks=(n+length-1)//length
        b=p['hour']//length
        def agg(v=None):return np.bincount(b,weights=v,minlength=blocks)
        counts=agg()
        err={k:agg((p[k]-p['y'])**2) for k in models}
        table=pd.DataFrame(dict(n=counts,positive=agg(p['y']).astype(int),**err))
        table.to_csv(OUT/f'{site}_loss{length}.tsv',sep='\t',index_label='block',float_format='%.14g')
        w=np.random.default_rng(213).integers(blocks,size=(5000,blocks))
        den=counts[w].sum(1)
        assert (den>0).all()
        for left,right in PAIRS+[(key,'xw') for key in EXTRA if key in p]:
            d=err[left]-err[right]
            low,high=np.quantile(d[w].sum(1)/den,[.025,.975])
            out.append([site,length,left,right,counts.sum(),err[left].sum()/counts.sum(),
                        err[right].sum()/counts.sum(),d.sum()/counts.sum(),low,high,
                        sum(d<0),sum(counts>0)])
    cols=['network','hours','left','right','n','left_bs','right_bs','diff','lo','hi','win','observed_blocks']
    return pd.DataFrame(out,columns=cols)

def run(site):
    train,=f.panels(f.caltech(),'ACN',[('train',split.TRAIN_START,split.TRAIN_END)],{})
    panel=swiss(30 if site=='swiss30' else 60) if site.startswith('swiss') else california(site)
    with threadpool_limits(limits=1,user_api='blas'):
        pred,t=predict(panel,train,site!='swiss30')
    LOCAL.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(LOCAL/f'{site}.npz',**pred)
    result=summarize(pred,len(panel.times)-WIN,site)
    result.to_csv(OUT/f'{site}_diff.tsv',sep='\t',index=False,float_format='%.13g')
    t.to_csv(OUT/f'{site}_time.tsv',sep='\t',index_label='fit',float_format='%.9g')
    print(result.query('hours==168').round(7).to_string(index=False),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('sites',nargs='*',default=['caltech','palo','swiss','swiss30'])
    for site in parser.parse_args().sites:run(site)
