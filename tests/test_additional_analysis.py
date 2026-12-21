"""Selman'ın ek analizleri: bölme ayrılığı, sızıntı, oran aralığı ve yeni fonksiyonlar.

Sentetik testler ham veri gerektirmez. Ham veri varsa gerçek Caltech bölmeleri de denetlenir.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import split, urbanev
from src.error_analysis import extremes, frame, hourly, outcome, summarize
from src.faz2.data import FEATURES, LAGS, features
from src.feature_importance import permutation_drop
from src.rf_optimization import configs, fit_and_score, select_best

HAS_ACN = Path("data/raw/acn").exists()


def test_caltech_split_dates_are_ordered_and_disjoint():
    hours = pd.date_range("2018-04-01", "2021-10-01", freq="h", tz="UTC")
    part = split.assign_split(hours)
    train, val, test = (hours[part.to_numpy() == k] for k in ("train", "val", "test"))
    assert train.max() < val.min() and val.max() < test.min()
    assert not set(train) & set(val) and not set(val) & set(test) and not set(train) & set(test)


def test_urbanev_split_dates_are_ordered_and_disjoint():
    hours = pd.date_range("2022-09-01", "2023-02-28 23:00", freq="h")
    part = urbanev.assign_split(hours).to_numpy()
    train, val, test = (hours[part == k] for k in ("train", "val", "test"))
    assert len(train) + len(val) + len(test) == len(hours)
    assert train.max() < val.min() and val.max() < test.min()


def _panel(hours=400, units=3, seed=0):
    rng = np.random.default_rng(seed)
    index = pd.date_range("2022-01-03", periods=hours, freq="h")
    return pd.DataFrame(rng.integers(0, 2, (hours, units)).astype(float), index=index,
                        columns=[f"u{i}" for i in range(units)])


def test_no_future_occupancy_in_any_feature_row():
    panel = _panel()
    x, seq, y = features(panel, panel.index)
    rng = np.random.default_rng(1)
    for k in rng.choice(len(y), 20, replace=False):
        changed = panel.copy()
        changed.iloc[LAGS + k:] = 1 - changed.iloc[LAGS + k:]  # hedef saat ve sonrası tersine
        cx, cseq, cy = features(changed, changed.index)
        np.testing.assert_array_equal(x[:k + 1], cx[:k + 1])
        np.testing.assert_array_equal(seq[:k + 1], cseq[:k + 1])
        assert not np.array_equal(y[k], cy[k])


def test_lag_columns_equal_shifted_target():
    panel = _panel()
    x, _, y = features(panel, panel.index)
    for lag in (1, 2, 3, 24, 168):
        col = FEATURES.index(f"lag{lag}")
        np.testing.assert_array_equal(x[lag:, :, col], y[:-lag])


def test_ratio_features_and_targets_stay_in_unit_interval():
    occupancy = pd.DataFrame({1: [0, 3, 5, 2] * 60, 2: [10, 0, 4, 7] * 60},
                             index=pd.date_range("2022-09-01", periods=240, freq="h"), dtype=float)
    zones = pd.DataFrame({"charge_count": [5, 10]}, index=[1, 2])
    ratio = urbanev.occupancy_ratio(occupancy, zones)
    assert ratio.min().min() >= 0 and ratio.max().max() <= 1
    x, seq, y = features(ratio, ratio.index)
    occ_cols = [FEATURES.index(c) for c in ("lag1", "lag2", "lag3", "lag24", "lag168", "mean6", "mean24")]
    assert x[..., occ_cols].min() >= 0 and x[..., occ_cols].max() <= 1
    assert y.min() >= 0 and y.max() <= 1 and seq.min() >= 0 and seq.max() <= 1


@pytest.mark.skipif(not HAS_ACN, reason="Ham Caltech verisi yok")
def test_real_caltech_splits_do_not_overlap():
    from src.faz2.data import dataset
    data = dataset("acn")
    hours = {k: pd.to_datetime(data[k]["hour"]) for k in ("train", "val", "test")}
    assert hours["train"].max() < hours["val"].min() and hours["val"].max() < hours["test"].min()
    for k in hours:
        assert len(data[k]["y"]) == len(hours[k]) * len(data[k]["id"])
        assert set(np.unique(data[k]["y"])) <= {0, 1}


def test_grid_has_six_configs_and_selection_breaks_ties_toward_smaller_model():
    grid = configs()
    assert len(grid) == 6 and {g["n_estimators"] for g in grid} == {50, 100, 150}
    table = pd.DataFrame([dict(n_estimators=150, max_depth=12, val_f1=.8),
                          dict(n_estimators=50, max_depth=12, val_f1=.8),
                          dict(n_estimators=50, max_depth=8, val_f1=.7)])
    assert select_best(table) == 1


def _toy(n=3000, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.random((n, len(FEATURES))).astype(np.float32)
    y = (x[:, 0] > .7).astype(int)
    return dict(x=x, y=y)


def test_fit_and_score_returns_validation_metrics_and_time():
    model, row = fit_and_score(dict(n_estimators=10, max_depth=4), _toy(), _toy(seed=1))
    assert row["val_f1"] > .95 and 0 < row["threshold"] < 1 and row["fit_seconds"] > 0
    assert {"val_precision", "val_recall", "val_accuracy"} <= set(row)


def test_permutation_drop_separates_signal_from_noise():
    train, val = _toy(), _toy(seed=1)
    model, row = fit_and_score(dict(n_estimators=10, max_depth=4), train, val)
    signal, _ = permutation_drop(model, val["x"], val["y"], row["threshold"], [0], repeats=2)
    noise, _ = permutation_drop(model, val["x"], val["y"], row["threshold"], [5], repeats=2)
    assert signal > .3 and abs(noise) < .05


def test_outcome_and_summary_counts():
    y, pred = np.array([1, 1, 0, 0, 0]), np.array([1, 0, 1, 0, 0])
    assert list(outcome(y, pred)) == ["TP", "FN", "FP", "TN", "TN"]
    s = summarize(pd.DataFrame(dict(y=y, pred=pred)))
    assert (s["tp"], s["fn"], s["fp"], s["tn"]) == (1, 1, 1, 2)
    assert s["error_rate"] == .4 and s["f1"] == .5 and s["false_occupied_rate"] == 1 / 3


def test_frame_maps_time_major_rows_and_local_hours():
    hours = np.array(["2021-01-02T08:00:00+00:00", "2021-01-02T09:00:00+00:00"])  # Cumartesi 00:00 ve 01:00 PST
    x = np.zeros((4, len(FEATURES)), dtype=np.float32)
    x[:, 0] = [1, 0, 0, 1]
    split_ = dict(x=x, y=np.array([1, 0, 1, 1]), hour=hours, id=np.array(["a", "b"]))
    df = frame(split_, np.array([.9, .1, .2, .8]), .5)
    assert list(df.unit) == [0, 1, 0, 1]
    assert list(df.local_hour) == [0, 0, 1, 1] and set(df.day_type) == {"weekend"}
    assert list(df.persistence) == [1, 0, 0, 1]
    table = hourly(df)
    assert set(table.day_type) == {"all", "weekend"}
    assert table[table.day_type == "all"].n.sum() == 4
    assert extremes(table, min_positives=1) == (0, 1)
