"""Faz 2 ön işlemleri ve eşik seçimi için çevrimdışı birim testleri."""
import numpy as np
import pandas as pd
import pytest

from src.faz2.data import features, load_panel, NORWAY_LOCATIONS, norway
from src.verify_results import validation_cutoff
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
    p, part, local = norway(tmp_path)
    assert (part[:168] == "history").all()
    assert list(part[[168, 168+6551, 168+6551+1465, -1]]) == ["train", "val", "test", "test"]
    assert (part == "test").sum() == 1464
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


@pytest.mark.parametrize("peak, message", [(.82, "Oran dosyası"), (11, "kapasiteyi")])
def test_urban_rejects_wrong_unit_or_capacity(monkeypatch, peak, message):
    index = pd.date_range("2022-09-01", periods=2, freq="h")
    tables = {"occupancy": pd.DataFrame({7: [0., peak]}, index=index),
              "zones": pd.DataFrame({"charge_count": [10]}, index=[7])}
    monkeypatch.setattr("src.urbanev.load_zone_tables", lambda _: tables)
    with pytest.raises(ValueError, match=message):
        load_panel("urban")


def test_acn_rejects_duplicate_session_before_hourly_aggregation(monkeypatch):
    sessions = pd.DataFrame({
        "sessionID": ["same", "same"], "siteID": [1, 1], "stationID": [1, 2],
        "connectionTime_utc": pd.to_datetime(["2019-01-01", "2019-01-02"], utc=True),
        "disconnectTime_utc": pd.to_datetime(["2019-01-02", "2019-01-03"], utc=True),
    })
    monkeypatch.setattr("src.load_data.load_caltech_sessions", lambda _: sessions)
    with pytest.raises(ValueError, match="duplicate_session_ids"):
        load_panel("acn")


def test_threshold_tie_takes_smallest_score_with_duplicates():
    y = np.array([1, 0, 0, 1])
    p = np.array([.1, .1, .1, .7])
    # Both cutoffs have F1 = 2/3, using 2 TP + 2 FP or 1 TP + 1 FN.
    assert optimal_threshold(y, p) == validation_cutoff(y, p) == .1


def test_rejects_duplicate_unit_ids():
    hours = pd.date_range("2019-01-01", periods=169, freq="h")
    panel = pd.DataFrame(0, columns=[1, 1], index=hours)
    with pytest.raises(ValueError, match="benzersiz"):
        features(panel, hours)
