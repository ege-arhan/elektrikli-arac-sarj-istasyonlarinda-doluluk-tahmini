"""Saatlik hedef panelleri ve geçmişe dayalı ortak özellikler."""
from pathlib import Path

import numpy as np
import pandas as pd

from src import load_data, split, urbanev

LAGS = 168
NORWAY_LOCATIONS = ["ASK", "BAR", "BOD", "OSL_S", "TRO_R"]
FEATURES = ["lag1", "lag2", "lag3", "lag24", "lag168", "mean6", "mean24",
            "hour_sin", "hour_cos", "dow_sin", "dow_cos", "weekend"]


def norway(raw):
    """Ortak gözlem dönemi olan beş lokasyon, yaz saati geçişlerinde UTC ızgarası."""
    df = pd.read_csv(raw / "Dataset1_charging_reports.csv", sep=";",
                     parse_dates=["plugin_time", "plugout_time"])
    df = df.loc[df.location.isin(NORWAY_LOCATIONS)].copy()
    for name in ("plugin_time", "plugout_time"):
        df[name] = df[name].dt.tz_localize(
            "Europe/Oslo", ambiguous="NaT", nonexistent="NaT"
        ).dt.tz_convert("UTC")
    keep = df.plugout_time > df.plugin_time
    print(f"Norveç: {len(df)} oturum, geçersiz/belirsiz {(~keep).sum()}")
    df = df.loc[keep]

    def events(name):
        return df.groupby([df[name].dt.ceil("h"), df.location]).size().unstack(fill_value=0)

    starts = events("plugin_time")
    ends = events("plugout_time")
    counts = starts.sub(ends, fill_value=0).sort_index().cumsum()
    local = pd.date_range("2018-12-25", "2020-01-31", inclusive="left",
                          freq="h", tz="Europe/Oslo")
    panel = counts[NORWAY_LOCATIONS].reindex(local.tz_convert("UTC"), method="ffill")
    # Aralık 2018 yalnızca 168 saat geçmiş sağlar. Test Aralık 2019'da başlar.
    part = np.select([local < "2019-01-01", local < "2019-10-01", local < "2019-12-01"],
                     ["history", "train", "val"], default="test")
    return panel, part, local


def load_panel(name, raw=Path("data/raw")):
    if name == "acn":
        sessions = load_data.load_caltech_sessions(raw / "acn")
        quality = load_data.session_quality_report(sessions)
        issues = {key: count for key, count in quality.items()
                  if not key.startswith("n_") and count}
        if issues:
            raise ValueError(f"ACN oturumları geçersiz: {issues}")
        panel = load_data.build_occupancy_matrix(sessions)
        return panel, split.assign_split(panel.index).to_numpy(), panel.index.tz_convert("America/Los_Angeles")
    if name == "urban":
        tables = urbanev.load_zone_tables(raw / "UrbanEVDataset")
        # Dryad'ın ilk sürümünde occupancy.csv oran içeriyordu.
        occupancy = tables["occupancy"]
        if occupancy.max().max() <= 1:
            raise ValueError("UrbanEV için dolu nokta sayısı içeren sürüm gerekli. "
                             "Oran dosyası kapasiteye yeniden bölünemez.")
        panel = urbanev.occupancy_ratio(occupancy, tables["zones"])
        if panel.max().max() > 1:
            raise ValueError("UrbanEV dolu nokta sayısı kapasiteyi aşıyor")
        return panel, urbanev.assign_split(panel.index).to_numpy(), panel.index
    if name == "norway":
        return norway(raw)
    raise ValueError(name)


def features(panel, local):
    """Hedef t, son gözlem t−1. Her birim için sıra t−24,…,t−1."""
    if len(panel) <= LAGS:
        raise ValueError("En az 168 geçmiş saat ve bir hedef saat gerekli")
    if not panel.index.equals(pd.date_range(panel.index[0], periods=len(panel), freq="h")):
        raise ValueError("Saatlik ızgara kesintisiz olmalı")
    if not panel.columns.is_unique or panel.columns.hasnans:
        raise ValueError("Birim kimlikleri eksiksiz ve benzersiz olmalı")
    v = panel.to_numpy(dtype=np.float32)
    if not np.isfinite(v).all() or v.min() < 0:
        raise ValueError("Eksik veya negatif ölçüm")
    seq = np.lib.stride_tricks.sliding_window_view(v[LAGS - 24:-1], 24, axis=0)
    hour = local[LAGS:].hour.to_numpy() * (2 * np.pi / 24)
    dow = local[LAGS:].dayofweek.to_numpy()
    day = dow * (2 * np.pi / 7)
    cal = [np.sin(hour), np.cos(hour), np.sin(day), np.cos(day), dow >= 5]
    lag = [v[LAGS - h:-h] for h in (1, 2, 3, 24, 168)]
    means = [seq[..., -h:].mean(axis=-1) for h in (6, 24)]
    cols = lag + means + [np.broadcast_to(c[:, None], lag[0].shape) for c in cal]
    x = np.stack(cols, axis=-1).astype(np.float32)
    return x, seq, v[LAGS:]


def dataset(name):
    panel, part, local = load_panel(name)
    x, seq, y = features(panel, local)
    times = np.array([h.isoformat() for h in panel.index[LAGS:]])
    units = np.array([str(c) for c in panel.columns])
    result = {}
    for key in ("train", "val", "test"):
        m = part[LAGS:] == key
        result[key] = dict(x=x[m].reshape(-1, len(FEATURES)), seq=seq[m].reshape(-1, 24),
                           y=y[m].ravel(), hour=times[m], id=units)
    return result
