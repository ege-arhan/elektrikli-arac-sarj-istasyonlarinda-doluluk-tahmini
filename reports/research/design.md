# Forecast comparison protocol | 21 December 2026

Local design note written before running this comparison. Phase 1 ACN class rates, preliminary models and site coverage were known. This is an exploratory retrospective study, without a public preregistration. The earlier test period overlaps some initial experiments.

The primary comparison is the pooled one-hour Brier score difference (XGBoost minus an empirical conditional probability) at Caltech. We also ask whether the sign changes when the comparator emits exactly 0 or 1 from the current observed state. Negative differences favour the fitted tree model. A difference with a paired weekly percentile interval spanning zero is treated as inconclusive. Zero is a descriptive reference only. No practically meaningful margin has been established.

We sample all points simultaneously at each UTC hour and require the entire six-hour horizon to fit inside each split. The other leads are 15, 180 and 360 minutes. Caltech follows the Phase 1 calendar. An external temporal and network shift is evaluated without refitting on Palo Alto in March–December 2020 for ports seen in January–February 2020. The 30-day trailing activity sensitivity and endpoint changes are descriptive. No comparison is used to select a replacement model. We stop after one fixed-seed fit per lead and integrity checks, retaining adverse results.

## Exploratory follow-up after the primary run

The frozen conditional table lost to persistence at Caltech and beat it in the external cohort. An additional check asks if updating the simple reference changes the ranking. At each test origin use exactly 720 prior hourly forecasts and their now-observed one-hour labels from that network, pooled by the same 96 cells with the same Laplace smoothing. Keep the four primary fits and measures unchanged. Compare one-hour Brier scores on the full panel, the trailing activity panel, and on the panel after a 720-hour test warm-up. This check changes both the data window and the access to local labels. It is an adaptive reference, outside the frozen transfer comparison.

## Matched update sensitivity after the rolling comparison

The one-hour ranking reversed in Palo Alto when comparing a frozen tree against a frequently updated table. To distinguish update policy from model class, reserve the first 720 test hours for local history, then refit both the table and XGBoost every 168 hours from the same previous 720 labelled hourly origins, with unchanged inputs and hyperparameters. Use each fit for the next week. Compare paired Brier scores on the resulting common panel. This sensitivity was chosen after seeing the adaptive result and is exploratory.
