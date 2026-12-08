# Experiment registry

The historical entries were checked against the development CI and frozen
baseline records. The underlying CI and review evidence is held in the private
development repository. This audited snapshot preserves the registry and frozen
aggregate results. Evaluation protocols differ between rows. AP means average
precision.

| ID | Experiment | Verification and outcome |
| --- | --- | --- |
| EXP-001 | Original baseline | Frozen original baseline, verified in development CI. Test AP 0.0819, ROC-AUC 0.5820. |
| EXP-002 | Feature ablation | CI verified. Original simulator, development AP 0.0885 with original features and 0.0880 with expanded features. |
| EXP-003 | Enhanced simulation | CI verified. Within the enhanced scenario, original, historical and enhanced features gave development AP 0.1514, 0.1452 and 0.1376. Scenario prevalences differ. |
| EXP-004 | Classifier comparison | CI verified. Original-feature logistic led the development comparison at AP 0.1530. |
| EXP-005 | Regularisation search | CI verified. Enhanced features and logistic C = 0.001 led two chronological development folds (mean AP 0.1417). |
| EXP-006 | Sigmoid calibration | CI verified with a separate development calibration window. Historical independent Brier moved from 0.07302 to 0.07300 on average, with improvements on one of three seeds. |
| EXP-007 | Independent robustness | CI verified on seeds 101, 202 and 303. Mean AP 0.1440, ROC-AUC 0.6375, top-20% precision 14.00% and recall 34.41%. |
| EXP-008 | XGBoost and CatBoost | CI verified. Best mean development AP 0.1078 and 0.1229, respectively, versus 0.1417 for matched enhanced-feature logistic. |
| EXP-009 | LightGBM | CI verified. Best mean development AP 0.1077 on enhanced features. |
| EXP-010 | Tabular foundation models | Time-bounded CPU runs verified with TabICL v2 and TabPFN v2. Matched final subset mean AP 0.1338 and 0.1743 versus 0.2161 for logistic. Current TabPFN 3.5 weight terms preclude execution without owner action. |
| EXP-011 | TabM | Two CPU configurations executed with chronological validation. TabM-mini led the TabM search. Independent mean AP 0.1055. |
| EXP-012 | Optuna | CI verified. Historical selected C = 0.00033615658217943465 and mean development AP 0.1428. A later environment rerun selected C = 0.0002356 (AP 0.1430). EXP-017 retained the historical frozen C. |
| EXP-013 | Landmark survival | Original CI execution and revised matched-cohort CPU run verified. Revised development three-month AP 0.1217, ROC-AUC 0.5926. |
| EXP-014 | Stacking | CI verified. Same-observation development AP 0.0945 for the stack and 0.1187 for logistic in the historical CI run, with a negative stacking result also on the later repeat. |
| EXP-015 | Conformal prediction | CI verified. Revised diagnostic run found 88.87% marginal coverage with 0% churn-class coverage. |
| EXP-016 | SHAP | CI verified. Revised diagnostic evaluated 1,400 observations across seven months and reconstructed raw logistic log odds to within 4.5e-16. |
| EXP-017 | Independent benchmark | Executed on seeds 404, 505, 606, 707 and 808. CatBoost was selected on development data. Logistic led on independent mean AP (0.1561). |

See the [methodology and execution commands](advanced_ml_research.md), [full findings](final_model_selection.md)
and [aggregate machine-readable results](results/).
