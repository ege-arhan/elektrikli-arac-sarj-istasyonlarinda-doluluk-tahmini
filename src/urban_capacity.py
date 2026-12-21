"""UrbanEV envanterleri ve saatlik test sonuçlarının kapsama duyarlılığı.

Eğitim ağırlıkları ve hedef tanımı değişmez. Kapasitesi iki envanterde
aynı olan bölgeler ve farklı olan bölgeler için hata ayrı hesaplanır.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.urbanev import load_zone_tables, occupancy_ratio

RAW = Path('data/raw/UrbanEVDataset')
OUT = Path('reports/faz2')


def capacities(zones, raw_stations, cleaned_stations):
    """TAZID üzerinden hizala. Yalnız değerlendirilen bölgeler dahildir."""
    def totals(stations):
        if stations.station_id.duplicated().any():
            raise ValueError('İstasyon kimliği yinelenmiş')
        return stations.groupby('TAZID').charge_count.sum().reindex(zones.index)

    registered = zones.charge_count
    raw = totals(raw_stations)
    cleaned = totals(cleaned_stations)
    if not registered.eq(raw).all():
        raise ValueError('Bölge ve ham istasyon kapasiteleri farklı')
    if not (cleaned.gt(0) & cleaned.le(registered)).all():
        raise ValueError('Filtreli kapasite eksik veya geçersiz')
    return registered, cleaned


def main():
    tables = load_zone_tables(RAW)
    raw = pd.read_csv(RAW/'20220901-20230228_station-raw/station_information.csv')
    cleaned = pd.read_csv(RAW/'20220901-20230228_zone-cleaned-aggregated/station_information.csv')
    zones, count = tables['zones'], tables['occupancy']
    all_cap, filtered = capacities(zones, raw, cleaned)
    output = dict(zone_count=len(zones), inventory_capacity=int(all_cap.sum()),
                  filtered_capacity=int(filtered.sum()),
                  raw_stations_in_zones=int(raw.TAZID.isin(zones.index).sum()),
                  cleaned_stations_in_zones=int(cleaned.TAZID.isin(zones.index).sum()),
                  fractional_cells=int((count % 1 != 0).sum().sum()), groups={})
    with np.load(OUT/'urban_test.npz') as data:
        ids = data['id'].astype(int)
        target = occupancy_ratio(count, zones).loc[pd.to_datetime(data['hour']), ids]
        np.testing.assert_array_equal(target.to_numpy(dtype=np.float32), data['y'])
        same = all_cap.eq(filtered).loc[ids].to_numpy()
        for group, selected in [('same', same), ('different', ~same)]:
            y = data['y'][:, selected].astype(float)
            if not y.size:
                continue
            scores = {}
            for model in ('persistence', 'prev_week', 'linear', 'rf', 'xgb', 'bilstm', 'hybrid'):
                residual = data[model][:, selected] - y
                scores[model] = dict(mae=float(abs(residual).mean()),
                                     rmse=float(np.sqrt((residual**2).mean())))
            output['groups'][group] = dict(zones=int(selected.sum()), n=y.size, metrics=scores)
    (OUT/'urban_capacity.json').write_text(json.dumps(output, indent=2) + '\n')


if __name__ == '__main__':
    main()
