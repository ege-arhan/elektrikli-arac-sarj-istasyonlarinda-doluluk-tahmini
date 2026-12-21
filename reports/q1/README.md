# Benchmark updates and missing history in charging occupancy forecasts

The research branch is separate from the course report. The question is how access to recent local observations, refitting and defaults for cells with no matching history affect model comparisons. The outcome is recorded occupancy one hour ahead. These data do not measure actual driver experience or energy use.

## What replicated?

A positive difference means higher Brier loss for the first method. Each primary row uses identical post-warm-up forecasts across methods. A frozen model uses the Caltech training archive. A weekly model fits on the preceding 720 local origin hours every 168 hours. The hourly table uses the same elapsed window at each origin.

| Panel | Port-hours | Frozen full tree minus hourly table | Weekly full tree minus weekly table | Weekly three-input tree minus weekly table |
|---|---:|---:|---:|---:|
| Caltech | 378,730 | −0.000196 | −0.000561 | +0.001526 |
| Palo Alto | 350,754 | +0.002032 | −0.000870 | −0.000100 |
| Switzerland 2026 | 719,439 | −0.000995 | −0.004102 | −0.001630 |

The reversal in Palo Alto failed the [Swiss replication criterion](protocol.md) recorded locally in commit 8249cf8 before the 2026 acquisition. The protocol was not publicly preregistered. California results were already known. The Swiss archive contains reported status, California uses session intervals. None is a random network sample.

In the 2026 Swiss panel the weekly table had 5,541 empty-cell queries across eight weeks. These contributed 98.14% of its net excess loss over one initial local fit. Returning the empirical probability conditional on state with Laplace smoothing for those queries reduced that excess by 97.35%. Holding the rows fixed, this single change reduced the weekly three-input tree advantage to 0.000025, with a paired interval including zero. The full tree kept a 0.002498 advantage.

### Temporal check and equal inputs

The [earlier-year plan](replay_protocol.md) was recorded locally in commit afd1bb9 after seeing 2026 results and before acquiring 2025 files. We applied the same calendar, selection and age limit to the same [SFOE archive](swiss_methods.md). Of 18,275 identifiers, 14,104 met the screen. We retained 256. The pinned archive lacks August and September 2025. The two months are unknown throughout. We used 16 files and scored 607,119 rows in 20 of the original 31 blocks. All 31 entered the resampling frame, including blocks with no rows. Operators and devices may overlap across years.

The paired weekly fallback minus default difference was −0.000145, interval [−0.000525, 0]. This is inconclusive. Of 6,596 unsupported queries, 6,086 occurred in the block starting 20 October 2025. Its training window had no complete records, so both rules returned 0.5. With only current state, local hour and weekend as inputs, the same window provided 9,288 labeled pairs. Requiring only the inputs that the table uses removed unsupported weekly queries in both years at the 60-minute archive age limit. The 30-minute 2026 sensitivity still had 218 unsupported queries. With both three-input models trained on these expanded rows and evaluated on the original test cases, weekly tree minus table differences were −0.000007 in both 60-minute panels, with both intervals spanning zero. This exploratory check does not establish equivalence.

## Reproduce from the repository root

Use a clean checkout and Python 3.12.12. The tested CPU environment was macOS Apple silicon with libomp and curl. First verify the distributed files, before re-running the analyses. Timings and floating-point outputs may change across runs. For aggregate checks no session or snapshot downloads are needed.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-q1.txt
shasum -a 256 -c reports/q1/SHA256SUMS
python -m src.research.audit
python -m src.q1.audit
python -m src.q1.grid --audit
python -m src.q1.local_start --audit
python -m src.q1.replay --audit
python -m src.q1.equal --audit
python -m pytest -q tests
```

Tests that check the original data skip without the local inputs. Aggregate audits check published totals, arithmetic and resampled intervals. They cannot verify the underlying device state. The checks overlap. Do not add their counts as independent experiments.

For refitting, obtain the 14 [ACN-Data](https://ev.caltech.edu/dataset) quarterly Caltech JSON files, 2018 Q2 through 2021 Q3, under data/raw/acn. Place the original [Palo Alto mirror](https://www.kaggle.com/datasets/venkatsairo4899/ev-charging-station-usage-of-california-city) ZIP at reports/research/palo.zip. Check both against [input hashes](../research/manifest.json). See [the previous analysis](../research/README.md) for data preparation and its separate four-horizon experiments. The SFOE archive requires source attribution and permission for commercial use. Review [terms and acquisition](swiss_methods.md). No raw records or individual predictions are redistributed.

```sh
python -m src.q1.swiss --download
python -m src.q1.swiss --year 2025 --download
python -m src.q1.study
python -m src.q1.metrics
python -m src.q1.support
python -m src.q1.verify_logit
python -m src.q1.local_start
python -m src.q1.palo
python -m src.q1.grid
python -m src.q1.grid --diagnostics
python -m src.q1.replay
python -m src.q1.equal
python -m src.research.verify_rolling
```

Rerun the numerical audits and tests after fitting. The study creates four local prediction archives under data/processed/q1. The Swiss 30-minute subset overlaps the 60-minute sample. Apple Accelerate emitted numerical warnings on matrix multiplication in logistic fitting. [Independent calculations](logit_check.tsv) for all 142 fits gave maximum absolute probability error below 1.14e-11 and Brier difference below 8e-16.

## Reading the files

* Each site has loss sums by 24, 168, 336 and 672 elapsed-hour blocks and a diff file with paired 95% percentile intervals from 5,000 draws, seed 213. They describe sensitivity conditional on observed forecasts. The time files contain measured fit and batch prediction seconds.
* xf, xw, xl denote full frozen, weekly and initial local trees. sf and sw use the three table inputs. cf, cw, rh (or ch) and cl are frozen, weekly, hourly and initial local tables. lw is the weekly logistic model. now uses current state. wb and lb use the state fallback. See [initial local fits](local_methods.md), [data quality masks](palo_methods.md), [calibration and decisions](metrics_methods.md), and [the exploratory history grid](grid_notes.md).
* [Support contrasts](support.tsv) and [costs](support_costs.tsv) change only table training eligibility or its fallback. The fit_n column counts eligible origins across the panel including warm-up, not a single fit. [Replay](replay.tsv) reports local-table controls in both Swiss periods. [Equal](equal.tsv) refits both smaller models on all available pairs. Their block files allow direct reaggregation. The primary rows and targets remain fixed within a panel. Equipment availability, energy delivery and causal impacts are outside this analysis.
