# Two-network sensitivity to history length, refresh cadence and forecast lead

This exploratory analysis follows [the grid plan](grid_protocol.md). The scoring period is a common 84-day subset of each California panel. All models use only current recorded state, local hour and weekend status. Every fit uses labeled rows from the network being scored. In particular, the frozen option here is fitted locally at the start of the scoring period. The original frozen Caltech transfer model, with additional history features, answers a separate question.

## Reproduction and files

Use the project root, the environment in `requirements-faz2.txt`, the 14 original ACN JSON archives and the Palo Alto ZIP listed in `reports/research/manifest.json`. The first two commands require raw data. The last two can run with the repository alone.

```bash
python -m src.q1.grid
python -m src.q1.grid --diagnostics
python -m src.q1.grid --audit
python -m pytest -q tests/test_q1_grid.py
```

- [Scores](grid_scores.tsv) record 480 configurations, including the number of evaluation rows, positive labels and scheduled fits. Refresh 0 holds the first local estimate fixed. Refresh 1, 7 or 30 updates every corresponding number of UTC days. No classifier encountered a single-class history. Daily estimates are reused at identical boundaries across schedules. The grid thus needs 3,360 distinct combinations of site, lead, window and fit boundary per method.
- [Weekly sums](grid_weekly.tsv) hold 5,760 rows. Divide the sum of `sse` by the sum of `n` within a configuration to recover its Brier score. The audit performs this check and reconstructs 216 [point differences](grid_contrasts.tsv). For daily minus frozen, `held_days` denotes history length. For 90 days minus 7 days it denotes refresh cadence. A negative difference favors the first policy.
- [Post-hoc diagnostics](grid_diagnostics.tsv) compare compressed and original-row fits at the first scoring hour for the one-hour horizon, all five histories and both panels. This check was added after noticing large errors on short Caltech histories. It made no change to model settings.

## Results

Caltech contributed 110,880 port-hours from 30 January through 23 April 2021 UTC. Palo Alto contributed 106,848 from 30 May through 21 August 2020 UTC. The one-hour occupied counts were 1,978 and 6,525 respectively. The November 2020 offline event in Palo Alto falls outside these windows. Earlier missing sessions may still affect labels and local training. This analysis uses the original unmasked intervals.

The table counts configurations with a strictly smaller Brier score for XGBoost than for the frequency table. Each horizon has 5 histories by 4 schedules per site.

| Network | 15 min | 60 min | 180 min | 360 min | All |
|---|---:|---:|---:|---:|---:|
| Caltech | 8/20 | 7/20 | 2/20 | 0/20 | 17/80 |
| Palo Alto | 20/20 | 19/20 | 15/20 | 11/20 | 65/80 |

Within a fixed network, horizon and history length, varying only the common refit schedule changed the sign of the tree minus table difference in 10 of 40 groups. The counts were 0, 2, 5 and 3 of 10 at the four successive horizons. In the two one-hour switches, the frozen tree exceeded the table loss by only 0.00000069 at Caltech (60-day history) and 0.00000167 at Palo Alto (90-day history). These sign changes alone provide little evidence of practical benefits.

The one-hour Brier scores below use 30 days of local training and a weekly refresh.

| Network | Table | Additive logistic | XGBoost |
|---|---:|---:|---:|
| Caltech | 0.008407 | 0.008503 | 0.010023 |
| Palo Alto | 0.034831 | 0.036150 | 0.034722 |

With network, lead, model and history held fixed, a daily refresh reduced loss relative to a single local fit in 101 of 120 pairs (table 35/40, logistic 28/40, tree 38/40). With cadence held fixed instead of history, the 90-day history beat the 7-day history in 79 of 96 pairs (table 32/32, logistic 16/32, tree 31/32). The same targets contribute to multiple contrasts. Counts summarize this design only. They cannot identify an optimal update interval or a probability of winning on a new network.

## Numerical and modeling limits

In ten checked first fits the largest absolute change in predicted probability from compressing repeated rows into counts was below 1.2 × 10⁻⁷ for XGBoost and below 8.5 × 10⁻¹⁰ for logistic regression over the 96 possible inputs. The test uses all training rows with unit weights and compares all cells against the weighted implementation. Floating-point tree construction can still differ between implementations. Other boundaries were not validated against expanded fits.

In the original-row Caltech fits the first 7-, 14- and 30-day models made no splits on current state in any of their 80 trees. The first 60- and 90-day ensembles each used that input in 81 splits. Training the 30-day model involved just 396 occupied origins among 39,600 observations. The frozen 30-day tree had Brier loss 0.017375, compared with 0.008384 for the frozen 90-day tree. Every first Palo Alto model split on current state. These observations are specific to the fixed tree settings, including a minimum child weight of 10. They cannot establish which hyperparameter or change in usage caused the pattern.
