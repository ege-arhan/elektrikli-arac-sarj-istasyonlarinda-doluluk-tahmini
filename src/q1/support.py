"""Post hoc audit of sparse status cells and comparator eligibility in Switzerland."""
import numpy as np
import pandas as pd
from src.q1.study import OUT, LOCAL, swiss, WIN
from src.research.forecast import SEED, REPS

def counts(t, cell, y, train, evaluate, span, step):
    # Save cumulative histories at every origin. Boundary b excludes labels beyond b.
    cov=t[train]*96+cell[train]
    def tab(weights):
        a=np.bincount(cov, weights=weights,minlength=span*96).reshape(-1,96)
        s=np.vstack([np.zeros((1,96)),a.cumsum(axis=0)])
        b=(t[evaluate]-WIN)//step*step+WIN
        dif=s[b]-s[b-WIN]
        i=cell[evaluate]
        exact=dif[np.arange(len(i)),i]
        parent=dif.reshape(-1,2,48).sum(axis=2)[np.arange(len(i)),i//48]
        return exact,parent
    n,total=tab(None)
    k,positive=tab(y[train])
    post=(k+1)/(n+2)
    return n,post,np.where(n==0,(positive+1)/(total+2),post)

def export(site):
    panel=swiss(30 if site=='swiss30' else 60)
    p=np.load(LOCAL/f'{site}.npz')
    y=panel.targets[60]
    t=np.arange(len(y))//256
    valid=np.isfinite(y)&np.isfinite(panel.x).all(1)
    use=valid&(t>=WIN)
    known=np.isfinite(panel.x[:,0])&np.isfinite(y)
    cell=np.nan_to_num(panel.x[:,0]*48+panel.x[:,1]+panel.x[:,3]*24).astype(int)
    assert np.array_equal(p['hour'],t[use]-WIN) and np.array_equal(y[use],p['y'])
    block=(t[use]-WIN)//168
    nb=block.max()+1
    draws=np.random.default_rng(SEED).integers(nb,size=(REPS,nb))
    stats=[];rows=[];cost=[];cb=[]
    for key,step in [('rh',1),('cw',168)]:
        for flag,mask in [('common',valid),('own',known)]:
            n,base,backoff=counts(t,cell,y,mask,use,len(panel.times),step)
            if flag=='common':
                np.testing.assert_allclose(p[key],base,atol=1e-12)
            for variant,prob in [('laplace',base),('backoff',backoff)]:
                free=p['now']==0
                for ratio in (1,2,5,10):
                    def loss(q):
                        occupied=(q[free]>=1/(1+ratio))
                        return np.where(occupied,1-p['y'][free],ratio*p['y'][free])
                    a=loss(p['xw'])
                    z=loss(prob)
                    sums=np.bincount(block[free],weights=a-z,minlength=nb)
                    ns=np.bincount(block[free],minlength=nb)
                    l,h=np.quantile(sums[draws].sum(1)/ns[draws].sum(1),[.025,.975])
                    for j,(count,value) in enumerate(zip(ns,sums)):
                        cb.append(dict(panel=site,fit=flag,prior=variant,ref=key,ratio=ratio,
                                       week=j,n=count,delta_sum=value))
                    cost.append(dict(panel=site,fit=flag,prior=variant,ref=key,ratio=ratio,
                                     n=len(a),xw=a.mean(),table=z.mean(),diff=(a-z).mean(),lo=l,hi=h))
                for tree in ('xf','xw','sw'):
                    v=(p[tree]-y[use])**2-(prob-y[use])**2
                    data=dict(panel=site,fit=flag,prior=variant,ref=key,tree=tree)
                    num=np.bincount(block,weights=v)
                    den=np.bincount(block)
                    lo,hi=np.quantile(num[draws].sum(1)/den[draws].sum(1),[.025,.975])
                    stats.append(dict(**data,fit_n=mask.sum(),n=len(n),unsupported=(n==0).sum(),
                           ref_bs=np.mean((prob-y[use])**2),delta=v.mean(),lo=lo,hi=hi))
                    for j,(d,c) in enumerate(zip(num,den)):
                        rows.append(dict(**data,week=j,delta_sum=d,n=c))
    return stats,rows,cost,cb

if __name__=='__main__':
    pair=[export(s) for s in ('swiss','swiss30')]
    for name,parts in zip(['support','support_blocks','support_costs','support_cost_blocks'],zip(*pair)):
        pd.DataFrame(sum(parts,[])).to_csv(OUT/f'{name}.tsv',sep='\t',index=False,float_format='%.13g')
