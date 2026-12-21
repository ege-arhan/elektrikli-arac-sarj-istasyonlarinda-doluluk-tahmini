# Palo Alto quality sensitivity and matched comparisons

## Reproduction

Run `python -m src.q1.palo` from the repository root, with the inputs and archived summaries described in [the original study](../research/README.md). The program checks the input hashes against the original manifest. The one-hour results use the original port roster, chronological partitions, 14 tree predictors, 96 frequency cells, 720-hour window and seed 213. The code uses two XGBoost threads. Before writing output it verifies the five Brier scores, the two previously reported paired intervals and the weekly refit loss totals against the archived experiment.

## Retrospective exclusion rule

The review identified an unusually long connection ending with the code *Station Offline*. Its elapsed time was 16 days, 9 hours and 8 minutes. Its total duration field reported 5 hours, 40 minutes and 12 seconds. This single record covers 393 hourly targets, 1.53% of the 25,637 recorded positives before warm-up exclusion. The records alone cannot resolve whether the connection persisted.

Before rerunning the fits, we defined a sensitivity analysis that flags this reason for termination or an absolute discrepancy exceeding 23 hours between the elapsed time in UTC and the recorded total duration. This stress test examines an issue already observed in the archive. It does not establish a validated fault detector. Among 19,610 retained sessions, five met the discrepancy criterion, including the one offline record. Four discrepancies lie within one minute of a positive integer multiple of 24 hours, consistent with a duration field that omits days. Two flagged sessions started after the final eligible target. The other three cover 446 hourly targets.

For each flagged interval [start, end), we treated every hourly tick in that interval on that port as unknown. A row at origin t was excluded if any of its 720 hourly readings from t−719 through t, or its target at t+1, was unknown. All methods share this evaluation mask. In the full sensitivity analysis the same rule also excludes local training rows, including pairs used in the hourly lookup. Windows retain their elapsed length, with no substitution from older dates. The two frozen models use only Caltech for fitting. The exclusions depend on retrospective session metadata and would not be available as real-time filters.

## Estimates and reproducible files

We compare five policies at the same one-hour lead on the Palo Alto panel after its first 720 origins. In the files, xf and cf denote the frozen XGBoost model and frozen table. ch is the hourly local table. xw and cw are the weekly local tree and table, both fitted to the same preceding 720 origins. All tables use additive smoothing. The tree has access to a richer history.

- [Quality counts](palo_qc.json) summarize the union of flagged intervals.
- [Block losses](palo_blocks.tsv) give sums of squared errors per model, training counts for each local weekly refit and evaluation counts. The last block is partial. The four scenarios overlap and must not be pooled.
- [Paired contrasts](palo_contrasts.tsv) report Brier score differences for model a minus model b. Each week keeps all ports together. We aggregate adjacent weeks into blocks of 168, 336 or 672 hours and retain the last partial block. We resample whole blocks with replacement 5,000 times. Each replicate divides the paired loss sum by its actual row count. The 2.5th and 97.5th percentiles describe variation across observed blocks, conditional on the forecasts. They do not characterize cross-network uncertainty or correct for testing multiple contrasts.

| Scenario | Scored rows | Occupied | Frozen tree minus hourly table | Weekly tree minus weekly table |
|---|---:|---:|---:|---:|
| Recorded | 350,754 | 20,836 | +0.002032 | −0.000870 |
| Original fits, masked scoring only | 348,148 | 20,320 | +0.002139 | −0.000818 |
| Masked local fitting and scoring | 348,148 | 20,320 | +0.002142 | −0.000810 |
| Complete weeks before the first flag | 195,888 | 9,989 | +0.001845 | −0.000615 |

The full mask removed 2,606 port-hours, including 516 positives. Under that mask, the 168-hour intervals were [+0.001883, +0.002399] for the frozen tree minus the hourly table and [−0.000996, −0.000641] for the weekly tree minus the weekly table. Both directions persisted with 336- and 672-hour blocks. The last scenario contains 22 complete weeks before 5 September 2020, the first flagged date. This stricter cutoff precedes the November offline record.

For the recorded panel, holding the hourly table constant gave a weekly-tree difference of −0.000816 [−0.001014, −0.000636]. Holding the weekly table constant gave a frozen-tree difference of +0.001978 [+0.001687, +0.002263]. The change from hourly to weekly table updates alone cannot account for the reversal. Switching from the frozen Caltech tree to a weekly local tree also changes the training network and history length, so the comparison does not isolate the effect of refresh frequency.
