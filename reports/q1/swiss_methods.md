# External OICP status panel

## Provenance and permissible use

Swiss Federal Office of Energy (SFOE), [Electric vehicle charging stations in real time](https://opendata.swiss/de/perma/ogd53@bundesamt-fur-energie-bfe), via ich-tanke-strom.ch. The [archived SFOE OICP documentation](https://github.com/SFOE/ichtankestrom_Documentation/blob/main/ich-tanke-strom-old/Access%20Download%20the%20data%20old.md) permits non-commercial use with source attribution. It requires prior permission for commercial use. Review the data owner's terms for any proposed redistribution. The MIT licence of the archive's software is separate from the data terms.

We used EBP Group's [SFOE historical archive](https://github.com/ebp-group/225469-BFE-Ladeinfrastruktur-Data/tree/eb287de55135197c608b29f14d456ffcd00394c5) at revision `eb287de55135197c608b29f14d456ffcd00394c5`. The 20 SHA-256 values in [swiss_qc.json](swiss_qc.json) address the monthly snapshot and status-interval Parquet files from January through October 2026. The source is the OICP feed before the November switch to OCPI. The monthly archive represents unchanged statuses by half-open intervals, based on snapshot commit timestamps. No raw data or individual EVSE identifiers are included in the report.

## Reconstruction

From the repository root, with the project Python 3.12 environment, PyArrow 19.0.1 and curl available, run

```sh
python -m src.q1.swiss --download
python -m pytest -q tests/test_q1_swiss.py
```

The command writes the local files under `data/raw/swiss/`. The generated panel.npz contains UTC hours as Unix seconds, site-wide snapshot ages in minutes, and a matrix of reported statuses. Re-running without `--download` reads the local copy. The program checks the input hashes against the existing report before writing the panel.

We joined each UTC hour to the most recent OICP archive capture at or before it. Of 7,296 hours, 463 had a capture older than 60 minutes and one preceded the first capture in the retrieved months. All EVSEs are missing for those hours. The other hours use the interval covering that instant, with start included and end excluded. Raw Available and Occupied map to 0 and 1 respectively. We deliberately exclude Reserved even though the archive's combined vocabulary folds reservations into occupied. Other statuses and absent intervals remain missing. The program rejects overlapping intervals and ambiguous snapshot times.

Screening used the 1,416 hours of January and February only. Of 18,312 EVSE identifiers in these two files, 10,594 had valid binary readings for at least 80% of all screening hours. The 256 smallest SHA-256 digests of these UTF-8 identifiers define the roster, with no occupancy-rate filter. Membership and order are fixed. The reported roster digest hashes the selected identifiers in that order separated by single line feeds without a final line feed. No future status is needed to select the roster.

## Hourly counts before forecast eligibility restrictions

| Source or missingness reason | January–October | March–October |
|---|---:|---:|
| Available | 1,398,049 | 1,090,711 |
| Occupied | 179,743 | 136,197 |
| Snapshot too old or unavailable | 118,784 | 117,504 |
| Unknown | 72,771 | 67,376 |
| No corresponding EVSE interval | 63,719 | 62,248 |
| OutOfService | 34,639 | 31,192 |
| Reserved | 71 | 52 |
| Total | 1,867,776 | 1,505,280 |

The denominator precedes any fit window, common-support restriction and horizon alignment. A separate verification counted valid screening ticks directly inside intervals and then used a backward as-of join to reproduce all 1,867,776 states, including missing readings. The raw verification test skips when the local panel is absent.

An archive update can reflect a change at a different EVSE. Capture age therefore bounds the time since a feed observation, not the age of each operator's last telemetry. The operator may itself lag actual availability. OICP occupancy and session-derived connection labels have different measurement mechanisms. Operator outages, changing roster coverage and gaps in archive captures can alter the population retained for scoring. The sample is not a probability survey of all devices in Switzerland. March–October performance is conditional on observable inputs and targets.
