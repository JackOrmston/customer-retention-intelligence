# Performance study

The original baseline was frozen and verified in development CI.
Logistic regression: test ROC-AUC 0.581979, AP 0.081889, prevalence 0.051462,
precision 0.078623, recall 0.37, flagged fraction 0.242178.

Study A: feature-only ablation on unchanged simulator, development seed 73.
Compare validation AP with identical logistic model and temporal partitions.
Study B: separately evaluate a revised simulator with persistent customer heterogeneity,
seasonality, adoption, support backlog and satisfaction. These are hypotheses, not
empirically validated business dynamics. Do not tune simulator to test scores.
Compare original and expanded features within each scenario; cross-scenario scores
are not direct model improvements. Reserve independent seeds for final evaluation.
No hidden persona, health, or cancellation propensity in model inputs.
