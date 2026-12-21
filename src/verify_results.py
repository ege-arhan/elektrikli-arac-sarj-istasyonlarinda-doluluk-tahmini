"""Bağımsız metrik hesabı, eşlenmiş hafta örneklemesi ve hata kesitleri."""
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path("reports/faz2")


def classification(y, pred):
    tp = int(np.count_nonzero(y & pred))
    fp = int(pred.sum() - tp)
    fn = int(y.sum() - tp)
    tn = y.size - tp - fp - fn
    return dict(tn=tn, fp=fp, fn=fn, tp=tp, accuracy=(tp+tn)/y.size,
                f1=2*tp/max(1,2*tp+fp+fn), recall=tp/max(1,tp+fn), precision=tp/max(1,tp+fp))


def bootstrap(y, pred, probability):
    # Tüm noktaları birlikte örnekle. Son kısmi bloğu da tut.
    starts = np.arange(0, len(y), 168)
    draws = np.random.default_rng(2026).integers(len(starts), size=(5000, len(starts)))
    def total(v):
        return np.add.reduceat(v.sum(axis=1), starts)[draws].sum(axis=1)
    return (2*total(y & pred)/(total(y)+total(pred)),
            total((y-probability)**2)/total(np.ones_like(y, dtype=int)))


def main():
    out, rows, checked = {}, [], 0
    for key in ['acn', 'urban', 'norway']:
        result = json.loads((ROOT/f'{key}.json').read_text())
        for fold in ('val', 'test'):
            d = np.load(ROOT/f'{key}_{fold}.npz')
            y = d['y'].astype(float)
            assert y.size == result['splits'][fold]['n']
            assert np.array_equal(d['persistence'][1:], y[:-1])
            assert np.array_equal(d['prev_week'][168:], y[:-168])
            assert np.allclose((d['xgb']+d['bilstm'])/2,d['hybrid'])
            if key == 'acn':
                y = y.astype(bool)
                last = d['persistence'].astype(bool)
                base = bootstrap(y, last, last.astype(float))
            for model, ref in result['metrics'][fold].items():
                p = d[model].astype(float)
                assert np.isfinite(p).all()
                mse = ((y-p)**2).mean()
                if key == 'acn':
                    assert ref['threshold'] == result['metrics']['val'][model]['threshold']
                    pred = p >= ref['threshold']
                    scores = dict(**classification(y,pred), brier=mse)
                    if fold == 'test':
                        changes = y != last
                        f1, bs = bootstrap(y,pred,p)
                        out[model] = dict(corrected=int((changes & (pred==y)).sum()),
                            introduced=int((~changes & (pred!=y)).sum()),
                            delta_f1_95=np.quantile(f1-base[0],[.025,.975]).tolist(),
                            delta_brier_95=np.quantile(bs-base[1],[.025,.975]).tolist())
                        months = np.array([s[:7] for s in d['hour']])
                        groups = [('month',m,months==m,slice(None)) for m in np.unique(months)]
                        groups += [('point',str(i+1),slice(None),i) for i in range(y.shape[1])]
                        for unit,label,a,b in groups:
                            target = y[a,b]
                            row = classification(target,pred[a,b])
                            if not target.any():
                                row.update(f1=None, recall=None)
                            rows.append(dict(group=unit,label=label,model=model,n=target.size,**row))
                else:
                    scores = dict(mae=abs(y-p).mean(),rmse=np.sqrt(mse),r2=1-mse/y.var())
                for k,v in scores.items():
                    np.testing.assert_allclose(v,ref[k],rtol=2e-6,atol=1e-9,err_msg=f'{key}/{fold}/{model}/{k}')
                checked += 1
    pd.DataFrame(rows).to_csv(ROOT/'acn_slices.tsv',sep='\t',index=False,float_format='%.8g')
    (ROOT/'acn_diagnostics.json').write_text(json.dumps(out, indent=2)+'\n')
    print(checked, 'model/bölüm sonucu doğrulandı.',out['xgb'],out['hybrid'])


if __name__ == '__main__':
    main()
