"""Reconstruct report-time Swiss OICP status at UTC hours (research use).

Source: Swiss Federal Office of Energy, ich-tanke-strom.ch, via EBP archive.
No individual identifiers or source observations are written to the public report.
"""

import argparse
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

COMMIT = "eb287de55135197c608b29f14d456ffcd00394c5"
REPO = "ebp-group/225469-BFE-Ladeinfrastruktur-Data"
URL = f"https://raw.githubusercontent.com/{REPO}/{COMMIT}/parquet/"
RAW = Path("data/raw/swiss")
OUT = Path("reports/q1")
MONTHS = [f"2026-{m:02}" for m in range(1, 11)]
CODES = {
    "Available": 0,
    "Occupied": 1,
    "Unknown": 2,
    "OutOfService": 3,
    "Reserved": 4,
    "EvseNotFound": 5,
}


def obtain(path):
    if not path.exists():
        tmp = path.with_suffix(".part")
        subprocess.run(
            [
                "curl",
                "-fsSL",
                "--retry",
                "3",
                "--max-time",
                "120",
                URL + path.name,
                "-o",
                str(tmp),
            ],
            check=True,
        )
        tmp.replace(path)
    return sha256(path.read_bytes()).hexdigest()


def seconds(series):
    if series.isna().any():
        raise ValueError("Incomplete time information")
    return series.astype("datetime64[s, UTC]").astype("int64").to_numpy()


def ages(hours, snapshots):
    """Age in minutes of the latest *archive snapshot*, not of the last status change."""
    if len(snapshots) == 0 or (np.diff(snapshots) <= 0).any():
        raise ValueError("Snapshot times must strictly increase")
    idx = np.searchsorted(snapshots, hours, side="right") - 1
    return np.where(idx >= 0, (hours - snapshots[idx]) / 60.0, np.inf)


def read_month(month):
    df = pd.read_parquet(
        RAW / f"status_intervals_{month}.parquet",
        columns=["evse_id", "valid_from", "valid_to", "status_raw"],
        filters=[("source", "=", "oicp")],
    )
    return df


def raster(df, hours, age, ports):
    """Cover [start,end) with exact hourly ticks, rejecting ambiguous input."""
    if df.evse_id.isna().any():
        raise ValueError("Missing EVSE identifier")
    cols = ports.get_indexer(df.evse_id)
    selected = cols >= 0
    df = df.loc[selected]
    cols = cols[selected]
    t0, t1 = seconds(df.valid_from), seconds(df.valid_to)
    if (t1 <= t0).any():
        raise ValueError("Invalid interval length")
    order = np.lexsort((t0, cols))
    clash = (cols[order[:-1]] == cols[order[1:]]) & (t0[order[1:]] < t1[order[:-1]])
    if clash.any():
        raise ValueError("Overlapping intervals in a single EVSE")
    lo, hi = hours.searchsorted(t0), hours.searchsorted(t1)
    raw_codes = df.status_raw.map(CODES).fillna(6).to_numpy(dtype=np.int8)
    # Difference array with signed interval events. Zero means no report.
    events = np.zeros((len(hours) + 1, len(ports)), dtype=np.int16)
    np.add.at(events, (lo, cols), raw_codes + 1)
    np.add.at(events, (hi, cols), -(raw_codes + 1))
    codes = events[:-1].cumsum(axis=0, dtype=np.int16) - 1
    codes[~(age <= 60)] = -2
    state = np.where((codes == 0) | (codes == 1), codes, np.nan).astype("float32")
    labels = {
        -2: "stale_or_no_snapshot",
        -1: "no_interval",
        6: "other",
        **{v: k for k, v in CODES.items()},
    }
    values, counts = np.unique(codes, return_counts=True)
    return state, {labels[int(k)]: int(v) for k, v in zip(values, counts)}


def choose(counts, n_hours, limit=256):
    eligible = counts.index[counts * 5 >= n_hours * 4]
    return pd.Index(
        sorted(eligible, key=lambda x: sha256(x.encode("utf8")).digest())[:limit]
    ), len(eligible)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--download", action="store_true", help="Fetch missing source files"
    )
    parser.add_argument('--year',type=int,choices=[2025,2026],default=2026)
    args = parser.parse_args()
    months = [m.replace('2026',str(args.year)) for m in MONTHS]
    suffix = '' if args.year == 2026 else '_2025'
    RAW.mkdir(exist_ok=True, parents=True)
    OUT.mkdir(exist_ok=True, parents=True)
    # These two months have neither snapshot nor interval files at COMMIT.
    absent = {"2025-08", "2025-09"}
    files = [
        RAW / f"{name}_{m}.parquet"
        for m in months if m not in absent
        for name in ("snapshots", "status_intervals")
    ]
    if not args.download and not all(p.is_file() for p in files):
        raise FileNotFoundError("Use --download to acquire the study inputs")
    with ThreadPoolExecutor(4) as pool:
        hashes = dict(zip([f.name for f in files], pool.map(obtain, files)))
    manifest = OUT / f"swiss{suffix}_qc.json"
    if manifest.exists() and hashes != json.loads(manifest.read_text())["sha256"]:
        raise ValueError("Swiss inputs do not match archived checksums")
    snapshots = pd.concat(
        [pd.read_parquet(f, filters=[("source", "=", "oicp")]) for f in files[::2]]
    )
    hours = pd.date_range(
        f"{args.year}-01-01", f"{args.year}-11-01", freq="h", inclusive="left", tz="UTC"
    )
    ticks = hours.as_unit("s").asi8
    age = ages(ticks, seconds(snapshots.observed_at))
    first = hours.month <= 2
    history = pd.concat([read_month(m) for m in months[:2]])
    all_ports = pd.Index(history.evse_id.unique())
    states, _ = raster(history, ticks[first], age[first], all_ports)
    counts = pd.Series(np.isfinite(states).sum(axis=0), index=all_ports)
    ports, n_eligible = choose(counts, int(first.sum()))
    if not len(ports):
        raise ValueError("No devices met eligibility")
    screening = states[:, all_ports.get_indexer(ports)]
    del history, states
    report = {
        "source": "SFOE ich-tanke-strom.ch",
        "repository": REPO,
        "commit": COMMIT,
        "sha256": hashes,
        "snapshots": len(snapshots),
        "first_snapshot": str(snapshots.observed_at.min()),
        "last_snapshot": str(snapshots.observed_at.max()),
        "jan_feb_seen": len(all_ports),
        "jan_feb_eligible": n_eligible,
        "sampled": len(ports),
        "missing_snapshots": int((~np.isfinite(age)).sum()),
        "stale_hours": int((np.isfinite(age) & (age > 60)).sum()),
        "monthly": {},
    }
    parts = []
    for i, m in enumerate(months, 1):
        idx = hours.month == i
        if m in absent:
            parts.append(np.full((int(idx.sum()), len(ports)), np.nan, dtype="float32"))
            report["monthly"][m] = {"no_archive": int(idx.sum()) * len(ports)}
            continue
        data = read_month(m)
        if (
            seconds(data.valid_from).min() < ticks[idx][0]
            or seconds(data.valid_to).max() > ticks[idx][-1] + 3600
        ):
            raise ValueError("Intervals extend outside their month")
        state, check = raster(data, ticks[idx], age[idx], ports)
        report["monthly"][m] = check
        parts.append(state)
    state = np.concatenate(parts)
    np.testing.assert_array_equal(state[first], screening)
    report.update(
        valid=int(np.isfinite(state).sum()),
        occupied=int(np.nansum(state)),
        n_hours=len(hours),
        roster_sha256=sha256("\n".join(ports).encode()).hexdigest(),
    )
    np.savez_compressed(RAW / f"panel{suffix}.npz", state=state, age=age, hours=ticks)
    manifest.write_text(json.dumps(report, indent=2) + "\n")
    print(
        state.shape,
        report["jan_feb_seen"],
        n_eligible,
        report["valid"],
        report["occupied"],
    )


if __name__ == "__main__":
    main()
