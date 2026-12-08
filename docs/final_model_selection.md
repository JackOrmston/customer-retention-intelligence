# Final model selection

**CatBoost is the prospectively selected candidate.** Its development selection
AP was 0.1394 versus 0.1351 for logistic regression. Fits, the choice of
candidate and sigmoid calibration were frozen before generating the five final
populations. Independent outcomes favour logistic regression. It led four of
the five seeds and averaged AP 0.1561 versus 0.1412 for CatBoost. Across the five
seeds, the paired mean AP difference for CatBoost minus logistic was −0.0150
(95% organisation-bootstrap interval −0.0274 to −0.0034). This is evidence
against treating the development winner as the strongest generalising model.

Retain CatBoost as the recorded selection under the frozen protocol. For the
next dashboard iteration, use logistic regression as the reference and present
CatBoost as the development-selected comparison. A new prespecified validation
would be needed to promote the independent AP leader to a confirmed selection.
Keep the outreach quota, probability reliability and observed prevalence
visible beside the rankings. The sample is synthetic, and the outreach metrics
measure identification of later churn rather than the effect of contacting a customer.

## Full cohort

The five independent populations contributed 18,882 organisation-months.
Results are unweighted means across populations. Dev AP uses the common
selection window. Test AP and ROC-AUC use raw scores. P@20% and R@20% are
precision and recall at a monthly outreach quota of 20%, rounded down.
Lift compares observed yield with random selection at the same monthly quotas.
The JSON includes per-seed precision, recall and F1 at threshold 0.5, raw and
calibrated log loss, reliability bins, and contracted MRR associated with simulated
accounts. MRR exposure does not estimate realised savings.

| Model | Dev AP | Test AP | ROC-AUC | Raw Brier | Calibrated Brier | Calibrated log loss | P@20% | R@20% | Lift |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic regression | 0.1351 | 0.1561 | 0.6450 | 0.0724 | 0.0714 | 0.2675 | 15.44% | 38.62% | 1.93× |
| Landmark survival | 0.1324 | 0.1439 | 0.6340 | 0.0719 | 0.0718 | 0.2694 | 14.81% | 37.11% | 1.86× |
| CatBoost | 0.1394 | 0.1412 | 0.6345 | 0.0720 | 0.0719 | 0.2699 | 14.28% | 35.93% | 1.80× |
| Random forest | 0.1278 | 0.1293 | 0.6164 | 0.0726 | 0.0725 | 0.2727 | 13.04% | 32.93% | 1.65× |
| Stacked ensemble | 0.1184 | 0.1152 | 0.6091 | 0.0733 | 0.0733 | 0.2778 | 12.18% | 30.83% | 1.54× |
| XGBoost | 0.1147 | 0.1133 | 0.5991 | 0.0730 | 0.0727 | 0.2738 | 11.92% | 30.12% | 1.51× |
| LightGBM | 0.1140 | 0.1090 | 0.5984 | 0.0732 | 0.0728 | 0.2742 | 11.65% | 29.47% | 1.48× |
| TabM-mini | 0.1140 | 0.1055 | 0.5919 | 0.0730 | 0.0728 | 0.2745 | 11.41% | 28.58% | 1.43× |
| Histogram boosting | 0.1011 | 0.0975 | 0.5571 | 0.0772 | 0.0732 | 0.2768 | 10.26% | 26.01% | 1.30× |
| Training prior | 0.0836 | 0.0797 | 0.5000 | 0.0733 | 0.0733 | 0.2781 | 7.58% | 18.88% | 0.95× |

![Full-cohort average precision and uncertainty](results/full_average_precision.svg)

Logistic had the strongest average outreach yield and lowest calibrated Brier
and log loss. Its 38.62% recall at 20% capacity corresponds to 1.93× random lift.
Its independent AP varied from 0.1161 to 0.2001. CatBoost ranged from 0.1138 to
0.1746. Calibration modestly reduced CatBoost Brier (0.07202 to 0.07194) and
reduced logistic Brier (0.07236 to 0.07141). The chart pools bins by row count
and omits bins with fewer than 50 rows; per-population bins remain in JSON.

![Reliability before and after sigmoid calibration](results/calibration.svg)

## Matched foundation cohort

Training used 768 observations. Each validation or test window contributed
512 sampled rows, selected without labels. The matched logistic comparator
outperformed both foundation models across all five final seeds. The paired AP
difference versus logistic was −0.0822 for TabICL v2 (95% interval −0.1256 to
−0.0488) and −0.0418 for TabPFN v2 (−0.0713 to −0.0163). These estimates apply
to the sampled cohort and the two-member CPU configurations.

| Model | Dev AP | Test AP | ROC-AUC | Raw Brier | Calibrated Brier | Calibrated log loss | P@20% | R@20% | Lift |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic regression | 0.2058 | 0.2161 | 0.6838 | 0.0761 | 0.0734 | 0.2704 | 17.91% | 42.77% | 2.15× |
| TabPFN v2 | 0.1676 | 0.1743 | 0.6644 | 0.0756 | 0.0748 | 0.2766 | 17.12% | 40.99% | 2.07× |
| TabICL v2 | 0.0981 | 0.1338 | 0.6373 | 0.0752 | 0.0755 | 0.2811 | 14.56% | 35.14% | 1.77× |

![Matched-cohort average precision and uncertainty](results/foundation_average_precision.svg)

## Survival analysis

All six horizons use the same 6,915 held-out development landmarks with full
administrative follow-up. Three-month cumulative risk has comparable AP and
Brier to fixed-horizon logistic on those exact observations.

| Months | ROC-AUC | AP | Brier | Observed survival | Predicted survival |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.5913 | 0.0423 | 0.0265 | 97.27% | 97.10% |
| 2 | 0.5949 | 0.0841 | 0.0516 | 94.50% | 94.21% |
| 3 | 0.5926 | 0.1217 | 0.0737 | 91.90% | 91.40% |
| 4 | 0.5964 | 0.1604 | 0.0934 | 89.40% | 88.62% |
| 5 | 0.5931 | 0.1875 | 0.1107 | 87.11% | 85.87% |
| 6 | 0.5948 | 0.2175 | 0.1254 | 85.02% | 83.17% |

Matched fixed-horizon logistic gave AP 0.1215,
ROC-AUC 0.5990 and Brier
0.07370. The survival curve increasingly
underestimated survival beyond three months. Across the independent full cohorts,
the three-month landmark risk ranked second by AP and gave 1.86× outreach lift.

![Predicted and observed survival curves](results/survival.svg)

## Computational efficiency

Measured on macOS 26.5.2, Apple Silicon, using CPU and one numerical thread.
Fit times include preprocessing. Foundation fit covers context and model setup.
Prediction time includes preprocessing and excludes metric calculation, sigmoid
application and upstream data generation. Stack fit includes its two base fits.
The survival predictor currently evaluates all six steps when retrieving three
months. Timings describe this implementation and workload.

| Cohort | Model | Fit (ms) | Mean inference per seed (ms) |
| --- | --- | ---: | ---: |
| Full | Logistic regression | 9.1 | 1.8 |
| Full | Landmark survival | 550.9 | 12.1 |
| Full | CatBoost | 262.9 | 11.5 |
| Full | Random forest | 405.2 | 17.0 |
| Full | Stacked ensemble | 70.4 | 10.2 |
| Full | XGBoost | 46.2 | 3.6 |
| Full | LightGBM | 51.9 | 8.6 |
| Full | TabM-mini | 2301.7 | 5.4 |
| Full | Histogram boosting | 103.4 | 7.9 |
| Full | Training prior | 7.8 | 1.9 |
| Matched | Logistic regression | 4.7 | 1.2 |
| Matched | TabPFN v2 | 29.9 | 6380.7 |
| Matched | TabICL v2 | 1354.9 | 618.7 |

Full benchmark process peak RSS was 687 MiB.
Foundation benchmark process peak RSS was 1563 MiB.
These are process high-water marks including imported libraries and retained
models. Per-estimator peaks and GPU memory were not measured. TabM-mini used
7,208 parameters, selection-window AP 0.1140 and validation AP 0.1072. The
17,416-parameter TabM configuration reached validation AP 0.1013. Both chose
their best checkpoint at the epoch-20 budget limit.

## Evidence and limitations

- [Full results and per-seed metrics](results/full_benchmark.json) and [pre-test freeze](results/full_freeze.json)
- [Matched foundation results](results/foundation_benchmark.json) and [pre-test freeze](results/foundation_freeze.json)
- [Horizon-level survival results](results/survival.json) and [conformal and SHAP diagnostics](results/extended_diagnostics.json)
- [Frozen protocol](final_benchmark_protocol.md), [implementation and reproduction](advanced_ml_research.md)
  and [licensing](dependency_licensing.md)

The organisation bootstrap resamples complete within-seed histories and pairs
models on the same draws. Intervals are conditional on the five fixed populations
and fitted models. They do not account for a broader distribution of production
populations, retraining variance, or simulator misspecification. Model
configurations, synthetic data and methods differ from the frozen baseline and
historical robustness studies. Direct performance changes against those
protocols are undefined.
