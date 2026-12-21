# Occupancy forecasts under temporal and network shift

This independent research extension uses a shared set of origins across four forecast leads. Its sample counts, inputs, tree model and selection rules differ from the one-hour course experiments. The course tables should stay separate.

## One-hour results

Smaller Brier scores indicate lower mean squared probability error. Every entry uses the same port-hours within its row. The final column is a follow-up that updates on local history.

| Test panel | Forecasts | Persistence | Frozen table | Frozen XGBoost | Local rolling table |
|---|---:|---:|---:|---:|---:|
| Caltech | 418,330 | 0.012825 | 0.014272 | 0.010415 | 0.010615 |
| Palo Alto | 388,914 | 0.045288 | 0.040755 | 0.037883 | 0.036105 |

The primary difference, XGBoost minus the frozen table, was −0.003857 at Caltech (paired 95% weekly interval −0.003963 to −0.003749) and −0.002871 in Palo Alto (−0.003265 to −0.002528). Both signs persisted across all four leads and the trailing-activity subset. Yet at one hour the F1 of XGBoost fell slightly below persistence in each network (0.7273 versus 0.7302 and 0.6559 versus 0.6565). At three and six hours XGBoost had higher F1 than persistence on both full panels.

The baseline itself is sensitive to evaluation coverage. At Caltech the frozen table lost to persistence on the full panel at one hour (difference +0.001447) and won on the active subset (−0.003197). The active mask retains only 165,183 of 418,330 observations. It changes the population and class mix.

When we updated the table on completed local observations, the one-hour XGBoost difference narrowed to −0.000199 at Caltech (−0.000314 to −0.000094) and reversed in Palo Alto (+0.001778, +0.001093 to +0.002341). Both directions persisted after excluding the first 720 origins and when restricting to active ports. Local updating, data source and history length change together in this exploratory comparison. It cannot isolate a model-family effect.

A second exploratory check compares both methods under identical weekly updating. After 720 hours of test history, both models were refit locally at each weekly boundary t using the 720 hourly origins immediately before t and their observed one-hour targets through t. XGBoost had lower Brier scores in both networks. The paired difference was −0.000561 at Caltech (−0.000706 to −0.000413, 41 blocks) and −0.000870 in Palo Alto (−0.001090 to −0.000678, 40 blocks). Thus, the external reversal against a frozen model did not persist with a shared update schedule. These are the same observations as the after720 subset. The feature sets still differ.

## Protocol

* A port is occupied at an instant if at least one connection interval contains it, including the start and excluding the end. Missing sessions imply zero recorded occupancy. Hardware outages and true vacancy cannot be distinguished. We evaluate leads of 15, 60, 180 and 360 minutes from UTC hour boundaries. We require 168 hours of history and all four targets inside the same period as the origin. Features may use earlier observations across boundaries. Forecasts assume state becomes available at each origin without reporting delay.
* Caltech has 31,424 sessions. The full grid uses the retrospective inventory of 55 ports, of which 54 had sessions before test. The inventory defines the panel, and port ID is omitted from predictor inputs. Training origins span 2 May 2018 to 30 September 2019 (681,505 rows). Validation spans October 2019 to February 2020 (200,310 rows). Test spans 1 November 2020 to 13 September 2021 (7,606 hours). March–October 2020 contribute no fitted labels. Earlier work on these records makes the exercise retrospective.
* The [City of Palo Alto release](https://data.paloalto.gov/datasets/194693/electric-vehicle-charging-station-usage-july-2011-dec-2020/) was read from a [public mirror](https://www.kaggle.com/datasets/venkatsairo4899/ev-charging-station-usage-of-california-city). We used only times, time zones, EVSE ID and port number. We converted Pacific time using the supplied offsets. Of 259,415 public rows, 20,123 overlap 2020 UTC. We fixed membership using EVSE ID × port number with a session overlapping January–February 2020. This retained 53 ports and 19,610 sessions, including the history period. Two overlapping starts are handled by interval union. Evaluation covers March–December 2020, with 7,338 origins. The frozen table, trees and F1 thresholds transfer directly. Recent state features come from the receiving network. Network and time effects cannot be separated. Both networks are in California.
* Persistence assigns the present state as probability. The frozen table estimates (k+1)/(n+2) from all Caltech training pairs at the given lead and current state × Pacific hour × weekend cell, pooling ports. Here k is the number occupied at the target among n matching histories. The 96 cells include both states. Each lead has a separate binary logistic XGBoost fit (80 trees, depth 4, rate 0.1, minimum child weight 10, histogram trees, seed 213, three threads). Its 14 inputs are current state, hour, day of week, weekend, states 1/2/3/6/24/168 hours earlier and trailing means over 6/24/168/720 hourly states including the present, using available history at the beginning. We maximize positive-class F1 over distinct validation scores and take the lowest threshold in a tie. Persistence uses 0.5.
* The activity sensitivity requires at least one occupied hourly observation among the last 720 readings including the origin. Endpoint changes can conceal intermediate events. We do not call a port operational merely because it was active recently.
* Paired differences use 5,000 resamples of consecutive non-overlapping 168-hour blocks with replacement, seed 213. Each draw keeps all ports together, retains a final partial block and divides summed loss by the actual number of sampled rows. Percentiles 2.5 and 97.5 describe variation across weeks conditional on the fit. They do not cover retraining variation, between-network uncertainty, serial effects beyond a week or multiple comparisons.
* The exploratory rolling estimate pools the same 96 cells locally, using origins from t−720 through t−1 hours with outcomes observed by t. The formula is unchanged. It includes the month before test at the start, including a Caltech recording gap represented as zeros. Adaptive comparison blocks start at the first included origin in each subset. The primary blocks start at the first full-panel origin and can contain zero retained rows in the activity sensitivity.

## Reproduction

Use the project Python 3.12 environment and requirements-faz2.txt. Obtain the 14 ACN files per the repository README. Place the unmodified Palo Alto ZIP in this folder as palo.zip. It is excluded from Git. No raw session data are redistributed in the tracked outputs.

```sh
python -m pytest tests/test_research_forecast.py -q
python -m src.research.forecast --palo reports/research/palo.zip
python -m src.research.rolling --palo reports/research/palo.zip
python -m src.research.matched --palo reports/research/palo.zip
python -m src.research.audit
```

For Caltech alone use `python -m src.research.forecast --out reports/research/acn-only` so the two-network tables remain intact. For a raw-data-free numerical check run only the audit command. It recomputes pooled scores from endpoint and block totals, converts bootstrap draws to multiplicities to verify paired intervals and checks adaptive point contrasts. It also verifies the matched weekly contrasts and intervals. It does not reproduce the hourly adaptive intervals.

The manifest records the primary code and input hashes, parameters and exact periods. The scores table contains counts, Brier scores, F1 and thresholds. The differences table reports model minus reference. The model columns in transitions and weekly are sums of squared errors. The rolling file reports one-hour differences versus the adaptive table. The matched files contain weekly losses and refit contrasts. The design note distinguishes the primary analysis from the follow-up.

With the original inputs, run `python -m src.research.verify_rolling` to reconstruct all 18 rolling contrasts and their intervals by explicitly selecting the preceding hours in each time cell. This check shares the raw grid and fixed model with the main code.
