# Forma metric definitions

| Metric | Definition |
| --- | --- |
| Closing MRR | Contracted monthly recurring revenue for organisations active at month end |
| ARR run rate | 12 × closing MRR |
| Active organisations | Paid organisations remaining after the month's cancellations |
| New organisations and new MRR | Joins during the month and the full contracted value of those joins, including customers who also cancelled that month |
| Cancellations and cancelled MRR | Terminal cancellations during the month and their contracted value, including same-month joins |
| Customer churn | Cancellations ÷ (opening customers + new organisations) |
| Opening customer retention | Share of organisations active at the previous month end that remain active |
| Revenue churn | MRR cancelled from the opening customer base ÷ opening MRR |
| Gross revenue retention | 1 − revenue churn for the opening base |
| Engagement and active users | Engagement is active users ÷ licensed seats, averaged across organisations with observed usage. Observed active users sum excludes missing observations |
| Adoption, satisfaction and onboarding | Adopted features out of 12, simulated satisfaction on a 0–100 scale and share of onboarding completed |
| Cohort retention | Share of original monthly joins active at each month end. Age one is the join month. Unelapsed horizons are blank |
| Three-month risk | Sigmoid-calibrated probability of cancellation during the three months after the selected month end |
| Outreach quota | Floor of eligible active organisations × selected capacity. Rank by descending risk, then ascending organisation ID |
| Contracted exposure | Sum of contracted MRR for the prioritised customers |
| Weighted exposure | Sum of contracted MRR multiplied by the customer's calibrated churn probability over the prioritised group |
| Outreach precision and recall | Observed churn among prioritised customers ÷ prioritised population, and observed churn among prioritised customers ÷ all observed churn |
| Survival | Product of one minus the predicted hazard at each step, conditional on being active at the selected landmark |

The MRR bridge uses opening MRR + new MRR − cancelled MRR. Customer counts
follow the corresponding opening + new − cancelled progression. There are no
plan migrations, seat changes, price changes or reactivations in the simulation.
Rates with zero denominators are undefined and display a dash. Month-over-month
rate deltas are percentage points. Measured zero and unknown are distinct.

Exposure metrics describe different summaries of the contracted book. They do
not incorporate an intervention effect or a realised loss estimate. Historical
outreach outcomes are shown only when the complete outcome window is observed.

## Reporting and evaluation notes

Opening MRR equals the prior month’s closing balance. The first month starts
at £0. ARR run rate annualises the closing contractual balance and represents
neither realised annual revenue nor a forecast. In December 2025 the seeded
£1,390,420 closing MRR annualises to £16,685,040. A rate increase from 2% to 3%
is a change of one percentage point.

| Research measure | Interpretation |
| --- | --- |
| Average Precision | Summary of precision over recall levels, with event prevalence as the no-skill baseline |
| ROC-AUC | Probability a random churner scores higher than a random non-churner, with half credit for ties |
| Outreach lift | Precision at the outreach quota divided by the underlying event prevalence |
| Calibration | Agreement between predicted probabilities and observed event rates |
| Brier score | Mean squared probability error. Lower is better |
| Bootstrap interval | Organisation-resampled uncertainty conditional on the populations and fits. Marginal intervals quantify each model's AP. Paired intervals quantify differences on the same resamples |
| CPU timing and RSS | Benchmark fit/scoring elapsed time for CPU workloads, including preprocessing. Peak RSS is the resident memory high-water mark of the entire process |
| Validated completeness | Observed values for a field divided by all validated records, including unknown field values in the denominator |
