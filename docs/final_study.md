# Final performance protocol

EXP-004 was verified in development CI. Best AP 0.152964, ROC-AUC 0.618917 (regularised logistic, original features).

EXP-005: select feature set and regularisation using two expanding chronological development folds with three-month label embargo. EXP-006: fit sigmoid calibration on a separate late development window. EXP-007: freeze selection and evaluate on seeds 101, 202, 303, late months only. Report raw and calibrated Brier, ROC-AUC, AP, prevalence and monthly top-20% outreach precision/recall. Do not use these seeds for subsequent tuning. Simulation remains unchanged. Results are synthetic and do not establish real-world validity.
