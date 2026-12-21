"""Faz 2 ön işlemleri ve eşik seçimi için çevrimdışı birim testleri."""
import numpy as np
import pandas as pd
import pytest

from src.faz2.data import features, NORWAY_LOCATIONS, norway
from src.faz2.train import evaluate, optimal_threshold


def test_only_strictly_previous_observations_and_same_unit():
    index = pd.date_range("2022-01-01", periods=180, freq="h")
    frame = pd.DataFrame({"a": np.arange(180), "b": np.arange(180) + 1000}, index=index)
    x, seq, y = features(frame, index)
    assert seq.shape == (12, 2, 24)
    np.testing.assert_equal(seq[0, 1], np.arange(1144, 1168))
    np.testing.assert_allclose(x[0, 0, :7], [167, 166, 165, 144, 0, 164.5, 155.5])
    assert y[0, 0] == 168
    frame.iloc[171:] = 0
    changed_x, changed_seq, _ = features(frame, index)
    np.testing.assert_equal(x[:4], changed_x[:4])
    np.testing.assert_equal(seq[:4], changed_seq[:4])


def test_missing_hour_rejected():
    index = pd.date_range("2022-01-01", periods=180, freq="h").delete(10)
    with pytest.raises(ValueError, match="kesintisiz"):
        features(pd.DataFrame({"a": np.ones(179)}, index=index), index)


def test_norway_utc_dst_and_disconnection(tmp_path):
    rows = [(place, "2018-12-24 06:00:00", "2018-12-24 07:00:00") for place in NORWAY_LOCATIONS]
    rows += [("ASK", "2019-03-31 01:00:00", "2019-03-31 04:00:00"),
             ("ASK", "2019-10-27 02:30:00", "2019-10-27 07:00:00")]
    pd.DataFrame(rows, columns=["location", "plugin_time", "plugout_time"]).to_csv(
        tmp_path / "Dataset1_charging_reports.csv", sep=";", index=False)
    p, _, local = norway(tmp_path)
    assert p.ASK.sum() == 2
    assert local[168] == pd.Timestamp("2019-01-01", tz="Europe/Oslo")
    assert p.index.to_series().diff().dropna().eq(pd.Timedelta(hours=1)).all()


def test_threshold_kept_when_test_labels_change():
    p = np.array([.1, .24, .25, .9])
    threshold = optimal_threshold(np.array([0, 0, 1, 1]), p)
    assert threshold == .25
    results = evaluate(np.array([0, 1, 0, 1]), p, threshold)
    assert results["threshold"] == .25
    assert results["f1"] == .5
    assert results["tn"] == results["fp"] == results["fn"] == results["tp"] == 1
