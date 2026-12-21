"""Tests of Swiss as-of selection, status coding, eligibility and panel integrity."""

import json
from hashlib import sha256

import numpy as np
import pandas as pd
import pytest

from src.q1.swiss import MONTHS, OUT, RAW, ages, choose, raster


def fixture_df():
    # Adjacent intervals over 00:00 and 01:00, plus a mid-hour stop.
    return pd.DataFrame(
        {
            "valid_from": pd.to_datetime(
                [0, 3600, 5400, 3600, 7200], unit="s", utc=True
            ),
            "valid_to": pd.to_datetime(
                [3600, 5400, 11000, 7200, 11000], unit="s", utc=True
            ),
            "status_raw": [
                "Occupied",
                "Available",
                "Reserved",
                "OutOfService",
                "Occupied",
            ],
            "evse_id": ["A", "A", "A", "B", "B"],
        }
    )


def test_swiss_snapshot_ages_and_duplicate_check():
    a = ages(np.arange(4) * 3600, np.array([3599, 3600, 10801]))
    np.testing.assert_equal(a, [np.inf, 0, 60, 120])
    with pytest.raises(ValueError, match="strictly"):
        ages(np.arange(4) * 3600, np.array([3600, 3600]))


def test_swiss_no_vacancy_imputation_or_stale_carry():
    state, counts = raster(
        fixture_df(),
        np.arange(4) * 3600,
        np.array([0, 5, 60, 60.1]),
        pd.Index(["A", "B"]),
    )
    np.testing.assert_equal(
        state, [[1, np.nan], [0, np.nan], [np.nan, 1], [np.nan, np.nan]]
    )
    assert counts == {
        "stale_or_no_snapshot": 2,
        "no_interval": 1,
        "Occupied": 2,
        "Available": 1,
        "Reserved": 1,
        "OutOfService": 1,
    }


def test_swiss_reject_ambiguous_overlap():
    df = fixture_df()
    df.loc[0, "valid_to"] += pd.Timedelta(seconds=1)
    with pytest.raises(ValueError, match="Overlapping"):
        raster(df, np.arange(4) * 3600, np.zeros(4), pd.Index(["A", "B"]))


def test_swiss_eligibility_exact_coverage_and_hash_order():
    counts = pd.Series({"foo": 79, "bar": 80, "baz": 84, "qux": 95})
    selection, eligible = choose(counts, 100, limit=2)
    assert eligible == 3
    assert (
        selection.tolist()
        == sorted(["bar", "baz", "qux"], key=lambda x: sha256(x.encode()).hexdigest())[
            :2
        ]
    )


@pytest.mark.skipif(
    not (RAW / "panel.npz").is_file(),
    reason="Build local Swiss panel to check source intervals",
)
def test_swiss_archived_panel_independent_asof():
    """Recompute eligibility by counting ticks per interval, then backward-join all pairs."""
    from collections import Counter

    with np.load(RAW / "panel.npz") as archive:
        states, age, ticks = archive["state"], archive["age"], archive["hours"]
    hours = pd.date_range(
        "2026-01-01", "2026-11-01", freq="h", inclusive="left", tz="UTC"
    )
    np.testing.assert_array_equal(ticks, hours.asi8 // 10**9)
    snapshots = pd.concat(
        [pd.read_parquet(RAW / f"snapshots_{month}.parquet") for month in MONTHS]
    )
    ts = pd.DatetimeIndex(snapshots[snapshots.source == "oicp"].observed_at).as_unit(
        "ns"
    )
    previous = ts.to_series().reindex(hours, method="ffill")
    delta = (hours.to_series() - previous).dt.total_seconds().fillna(np.inf) / 60
    np.testing.assert_array_equal(delta, age)
    freq = Counter()
    source = []
    for month in MONTHS:
        frame = pd.read_parquet(
            RAW / f"status_intervals_{month}.parquet",
            columns=["evse_id", "valid_from", "valid_to", "status_raw"],
            filters=[("source", "=", "oicp")],
        )
        if month in MONTHS[:2]:
            active = frame[frame.status_raw.isin(["Available", "Occupied"])]
            ok = hours[(hours.month <= 2) & (delta <= 60)]
            qty = ok.searchsorted(active.valid_to) - ok.searchsorted(active.valid_from)
            freq.update(
                pd.Series(qty, index=active.evse_id).groupby(level=0).sum().to_dict()
            )
            source.append(frame)
            if month == MONTHS[1]:
                eligible = [i for i, count in freq.items() if count >= 0.8 * 59 * 24]
                ports = sorted(
                    eligible, key=lambda s: sha256(s.encode("utf-8")).hexdigest()
                )[:256]
                qc = json.loads((OUT / "swiss_qc.json").read_text())
                assert len(eligible) == qc["jan_feb_eligible"]
                assert (
                    sha256("\n".join(ports).encode()).hexdigest() == qc["roster_sha256"]
                )
                source = [s[s.evse_id.isin(ports)] for s in source]
        else:
            source.append(frame[frame.evse_id.isin(ports)])
    joined = pd.concat(source).sort_values("valid_from")
    left = pd.MultiIndex.from_product(
        [hours, ports], names=["tick", "evse_id"]
    ).to_frame(index=False)
    joined["valid_from"] = joined.valid_from.astype(hours.dtype)
    result = pd.merge_asof(
        left,
        joined,
        left_on="tick",
        right_on="valid_from",
        by="evse_id",
        direction="backward",
    )
    mask = result.tick.lt(result.valid_to) & np.repeat(
        delta.le(60).to_numpy(), len(ports)
    )
    obs = result.status_raw.map({"Available": 0.0, "Occupied": 1.0}).where(mask)
    np.testing.assert_array_equal(obs.to_numpy().reshape(states.shape), states)
