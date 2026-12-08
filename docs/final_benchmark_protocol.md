# EXP-017 independent benchmark protocol

Frozen before any final population was generated. The existing enhanced simulation,
quality processing, feature allowlist and three-month paid churn label remain fixed.
Development uses seed 73. Fit on landmarks whose three-month label ends before
July 2024. Use July–September 2024 for AP-based TabM selection, early stopping and the
stack's meta-learner. Fit sigmoid on January–March 2025 (complete labels before July).
Use July–September 2025 from independent seeds 404, 505, 606, 707 and 808 as the
final cohort. Every model in a given comparison scores the same organisation-months.

Full-cohort candidates are the training prior; Optuna logistic (exact EXP-012 C
from the CI log); random forest and histogram boosting from EXP-004; XGBoost,
CatBoost and LightGBM from EXP-008/009; logistic/LightGBM stack from EXP-014;
the landmark hazard model (three-month cumulative risk); and TabM with the better
development AP from the two prespecified configurations. The survival estimator
uses only hazards observed before July 2024. Each score is reported with both raw
and sigmoid-calibrated probability metrics. The deployment recommendation is
the full-cohort winner by raw AP on the January–March calibration window,
which is separate from estimator fitting and early stopping. Freeze the recommendation before generating final populations. Final outcomes
characterise generalisation and are never used to select or tune models.

Run foundation models as a separate, matched cohort due to CPU context cost.
Use deterministic uniform row sampling, 768 training rows and at most 512 rows
per evaluation window, shared by TabICL v2, TabPFN v2 (public checkpoints) and matched
logistic. This measures performance within the sampled cohort. Final
foundation-model scores must never be pooled with the full-cohort ranking.

Report per-seed and unweighted mean AP, ROC-AUC, Brier, log loss, calibration
curves, threshold-0.5 precision/recall/F1 and top-20% monthly outreach
precision/recall/lift. Break ties by organisation identifier. Compare against
the expected event yield under monthly random selection with the exact same quotas.
Measure fit and inference elapsed time and document memory scope. Report 95%
percentile intervals from 300 paired organisation bootstrap replicates within
each final seed for mean AP and AP difference versus logistic. Retain all
monthly observations of each sampled organisation. The intervals condition on
the five tested populations and fitted models. Report per-seed values for stability.
