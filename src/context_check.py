"""Ek inceleme. Bir önceki saatin arşiv havası veya bölge fiyatları."""
import json
import hashlib
from pathlib import Path

import joblib
import numpy as np
from sklearn.base import clone
from src.features import weather
from src import urbanev
from src.faz2.data import dataset, load_panel, LAGS
from src.faz2.train import OUT, evaluate, optimal_threshold


def inputs(name):
    panel, part, _ = load_panel(name)
    if name == 'acn':
        path = weather.default_weather_path()
        if not path.exists():
            weather.save_weather(weather.fetch_hourly_weather('2018-04-25', '2021-09-14'))
        w = weather.load_weather().reindex(panel.index).shift(1).to_numpy()
        values = np.repeat(w[:, None, :], panel.shape[1], axis=1)
    else:
        tables = urbanev.load_zone_tables(Path('data/raw/UrbanEVDataset'))
        values = np.stack([tables[c].reindex_like(panel).shift(1).to_numpy()
                           for c in urbanev.PRICE_COLUMNS], axis=2)
    values = values[LAGS:].astype('f')
    assert np.isfinite(values).all()
    data = dataset(name)
    for key, d in data.items():
        extra = values[part[LAGS:] == key].reshape(len(d['y']),-1)
        d['x'] = np.column_stack((d['x'], extra))
    return data


def main():
    results = {}
    for name in ['acn', 'urban']:
        data = inputs(name)
        model = clone(joblib.load(OUT/f'{name}.joblib')['models']['xgb'])
        model.fit(data['train']['x'],data['train']['y'])
        results[name] = {}
        threshold = None
        for key in ['val','test']:
            d = data[key]
            if name == 'acn':
                p = model.predict_proba(d['x'])[:,1]
                if key == 'val':
                    threshold = optimal_threshold(d['y'],p)
            else:
                p = model.predict(d['x']).clip(0,1)
            results[name][key] = evaluate(d['y'],p,threshold)
    results['weather_sha256'] = hashlib.sha256(weather.default_weather_path().read_bytes()).hexdigest()
    (OUT/'context.json').write_text(json.dumps(results,indent=2)+'\n')
    print(results)


if __name__ == '__main__':
    main()
