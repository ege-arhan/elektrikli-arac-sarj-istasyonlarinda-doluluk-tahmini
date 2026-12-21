# Post-hoc control for training location and window length

We asked how much weekly updating changes loss after both methods have already learned from their first 720 local origin hours. This diagnostic was added after the transfer and weekly results had been inspected. The original frozen predictors in the main transfer comparison were fitted on a longer Caltech archive. They differ from all initial local fits here.

Run `python -m src.q1.local_start` after `src.q1.study`. It reads the same local panels and the unmodified prediction archives for Caltech, Palo Alto and Switzerland (60-minute age limit). For an aggregate-only audit run `python -m src.q1.local_start --audit`. Tests are in `tests/test_q1_local_start.py`.

## Design

We apply the main complete-case rule to the fourteen input features and one-hour target. The first local fit uses eligible origins in hours 0–719 and outcomes through hour 720. Its parameters remain fixed while inputs advance at every forecast. Weekly fits use the preceding 720 origin hours, refreshing every 168 hours from hour 720. The hours, states and outcomes match the main experiment. All first-week probabilities match exactly within each model family. The results include this common week and a second analysis excluding it. The calendar window length is identical across policies, though the number of eligible Swiss training observations varies with coverage.

- `xl` and `xw` are the full 14-input tree with initial local and periodic weekly fits.
- `cl` and `cw` are the initial and weekly Laplace-smoothed tables on 96 current-state, hour and weekend combinations.
- `lb` and `wb` are the corresponding tables with fallback. If no training observations match the full cell, the probability is (k + 1)/(n + 2), where k and n count positive outcomes and eligible rows at the same current state in that fit. When the state is also unseen this remains 0.5.

[Weekly totals](local_blocks.tsv) are sums of squared probability errors across eligible port-hours in each block, including the final partial block. `lmiss` and `wmiss` count forecast rows whose exact cell lacks training support in the initial and weekly tables respectively. `wmiss_delta_sum` is the sum of the weekly minus initial squared-error differences on the latter rows, with ordinary Laplace smoothing. [Main contrasts](local_contrasts.tsv) and [fallback contrasts](local_backoff.tsv) use the pooled loss difference with actual row denominators, with 2.5th and 97.5th percentiles of 5,000 paired resamples of entire 168-hour blocks with replacement, seed 213. These intervals condition on the observed models and weeks. They do not cover new networks or account for post-hoc selection.

## Results

Weekly minus initial local Brier score on all common test rows, with negative values favoring weekly fits.

| Site | Rows | Full tree | Table | Table with fallback |
|---|---:|---:|---:|---:|
| Caltech | 378,730 | −0.000798 | −0.000516 | −0.000483 |
| Palo Alto | 350,754 | −0.000710 | −0.001423 | −0.001423 |
| Switzerland | 719,439 | +0.000234 | +0.001649 | +0.000044 |

At Palo Alto the first local tree already had slightly lower loss than the weekly table, with a difference of −0.000160 and a paired interval of [−0.000383, +0.000030]. The interval includes zero. The apparent advantage of the updated table over a tree transferred from Caltech therefore does not demonstrate that weekly refresh is necessary to recover the tree's ranking.

At Swiss ports, 5,541 of 719,439 evaluation rows lacked exact cell support under weekly fits, versus zero under the initial fit. Their contribution to the net excess squared error of the weekly table was 1,163.97 of 1,186.07 (98.14%). With the same state fallback under both schedules, the weekly-minus-initial difference had an interval of [−0.000076, +0.000177]. The weekly tree difference was also uncertain [−0.000029, +0.000764]. The block beginning 23 June 2026 contributed +168.48 in squared-error sums to the latter comparison, whose net excess was +168.00 across all weeks. Positive and negative contributions can cancel. Excluding the identical first block preserved all six method-by-network directions for the original tree and table and all three for fallback. These within-network comparisons measure two implemented update policies over the observed period. They do not identify a universal preferred update cadence.
