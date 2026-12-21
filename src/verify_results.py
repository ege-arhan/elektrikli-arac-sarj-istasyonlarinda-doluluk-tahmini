"""Bağımsız metrik hesabı, eşlenmiş hafta örneklemesi ve hata kesitleri."""
import argparse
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


def validation_cutoff(y, probability):
    """Her farklı skorda dolu F1'ini doğrudan say, eşitlikte küçük eşiği al."""
    scores, codes = np.unique(probability.ravel(), return_inverse=True)
    tp = np.bincount(codes, weights=y.ravel())[::-1].cumsum()[::-1]
    positives = np.bincount(codes)[::-1].cumsum()[::-1]
    return scores[np.argmax(2*tp/(positives+y.sum()))]


def verify_raw(key):
    """Bölme sınırlarındaki gecikmeler dahil, kayıtlı eksenleri ve hedefleri denetle."""
    import joblib
    from scipy.special import expit
    from src.faz2.data import LAGS, features, load_panel
    panel, part, local = load_panel(key)
    x, _, targets = features(panel, local)
    # Sadece yerel eğitimden gelen güvenilir model dosyasını kullan.
    saved = joblib.load(ROOT/f"{key}.joblib")
    linear, scale = saved["models"]["linear"], saved["scale"]
    scaler, estimator = linear[0], linear[1]
    in_train = part[LAGS:] == "train"
    train = x[in_train].reshape(-1, x.shape[-1])
    mean, variance = train.mean(axis=0, dtype=float), train.var(axis=0, dtype=float)
    np.testing.assert_allclose(scaler.mean_, mean, atol=1e-10)
    np.testing.assert_allclose(scaler.var_, variance, atol=1e-10)
    np.testing.assert_allclose(scale["center"], mean.astype("f"))
    np.testing.assert_allclose(scale["spread"], np.sqrt(variance).clip(1e-6).astype("f"))
    np.testing.assert_allclose(scale["mean"], targets[in_train].mean())
    np.testing.assert_allclose(scale["sd"], targets[in_train].std())
    max_error = 0.0
    for fold in ("val", "test"):
        mask = (part == fold) & (np.arange(len(part)) >= LAGS)
        with np.load(ROOT/f"{key}_{fold}.npz") as d:
            times = [stamp.isoformat() for stamp in panel.index[mask]]
            np.testing.assert_array_equal(times, d["hour"])
            np.testing.assert_array_equal(panel.columns.astype(str).to_numpy(), d["id"])
            for field, lag in (("y", 0), ("persistence", 1), ("prev_week", LAGS)):
                expected = panel.shift(lag).loc[mask].to_numpy(dtype=np.float32)
                np.testing.assert_array_equal(expected, d[field])
            # Matris çarpımı kullanmadan, her sütunu ayrı çarpıp topla.
            inputs = x[mask[LAGS:]].astype(float)
            normalized = (inputs - scaler.mean_) / scaler.scale_
            linear_sum = (normalized * estimator.coef_.ravel()).sum(axis=-1) + estimator.intercept_
            expected = expit(linear_sum) if key == "acn" else linear_sum
            expected = np.clip(expected, 0, None if key == "norway" else 1)
            np.testing.assert_allclose(expected, d["linear"], rtol=0, atol=1e-5)
            max_error = max(max_error, float(np.abs(expected - d["linear"]).max()))
    print(f"{key}: ham veri ve eğitim ölçeği doğrulandı, en büyük doğrusal fark {max_error:.8g}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-raw", action="store_true",
                        help="Ham veri, referans, eğitim ölçeği ve doğrusal model çıktısını denetle")
    args = parser.parse_args()
    out, rows, checked = {}, [], 0
    for key in ['acn', 'urban', 'norway']:
        if args.check_raw:
            verify_raw(key)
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
            models = {"persistence", "prev_week", "linear", "rf", "xgb", "bilstm", "hybrid"}
            assert set(result["metrics"][fold]) == models
            for model, ref in result['metrics'][fold].items():
                p = d[model].astype(float)
                assert np.isfinite(p).all()
                mse = ((y-p)**2).mean()
                if key == 'acn':
                    if fold == "val":
                        expected = .5 if model in ("persistence", "prev_week") else validation_cutoff(y, p)
                        assert ref["threshold"] == expected, f"{model} doğrulama eşiği tutarsız"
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
