# Advanced ML methodology and reproduction

[EXP-017 was frozen in advance](final_benchmark_protocol.md).
The source is a seeded fictional B2B subscription simulation. Monthly aggregate
measurements are available at the **end of the indexed month**. The paid churn
outcome begins in the next month. Rolling features are backward-looking, and
predictors use an explicit allowlist of observable columns. No organisation ID,
simulator persona, latent health, pressure or cancellation propensity is a model input.

## Development and evaluation

The last label month in each fit window is strictly earlier than the next
development partition. Seed 73 supplies the fit, architecture validation, and
sigmoid calibration cohorts. Fresh seeds 404, 505, 606, 707 and 808 supply only late
2025 held-out observations. TabM fits the existing median-imputation, scaling and
one-hot preprocessing on its fit window, uses a seeded AdamW optimisation loop with
member-wise cross entropy, averages member probabilities, and restores its highest
validation AP checkpoint. The full benchmark uses two bounded architectures and
the matched foundation benchmark uses a deterministic row sample shared by all
three models. Foundation comparative results only describe the sampled cohort.

For missing data, the silver cleaning layer retains unknown usage and support
counts as missing, and train-fitted numeric preprocessing imputes medians with
missing indicators for columns observed missing at fit. A first or missing
one-month engagement change maps to zero in the historical feature definition
and is not distinguished by its own indicator. An observed-count feature
partly describes recent usage availability. The benchmark preserves this established
definition. No observed plan category is learned from validation or final rows.

## Survival

Build landmarks from the same cleaned, sorted histories as the fixed-horizon
classifier. Exclude terminal rows. Administrative follow-up ends at the last
simulated calendar month. In training, censor again at the last observable month
strictly before the evaluation cutoff. A landmark emits one person-period row per
observed month up to the first event or censoring. Estimate step-specific baseline
hazards with categorical horizon intercepts and common regularised feature effects.
The product of monthly survival probabilities yields a survival curve.

The six-horizon development analysis retains the same 6,915 landmarks with full
six-month administrative follow-up. Horizon-specific ROC-AUC and Brier directly
compare cumulative event predictions with observed outcomes on this cohort, so
censoring weights are unnecessary here. The three-month classification check uses
the exact same organisation-month keys and labels. The independent three-month
landmark estimate likewise scores every classification observation. The training
information differs by design. The hazard model can use a partially observed
landmark, while the fixed-horizon classifier needs the entire outcome window.

A conventional Cox baseline and global concordance index were considered.
The model target is risk at repeated calendar-month landmarks, with tied discrete
event times and overlapping follow-up. A naive Cox fit or concordance calculation
would treat dependent replicas as distinct time origins. The discrete-time
benchmark and common-cohort horizon metrics are the primary survival evaluation.

## Conformal and SHAP diagnostics

Experiment 015's nominal 90% marginal threshold achieved 88.87% observed
coverage. Non-churn coverage was 96.16% across 7,921 outcomes. Coverage was zero
for all 650 churn cases. Empty sets were 3.82%, singleton sets 96.18% and ambiguous
sets 0%. The marginal set is unsuitable for churn triage. Temporal drift and
repeated organisations break the exchangeability premise of ordinary split
conformal; neither marginal nor class-specific coverage carries to new cohorts
as a guarantee. [Machine-readable diagnostics](results/extended_diagnostics.json)

Experiment 016 explains the fitted **uncalibrated logistic log odds**, using a
500-row fit-window background and 200 randomly sampled test observations per
month across seven months. SHAP values reconstruct the model's log odds with
maximum residual 4.5e-16. Tenure, adoption, satisfaction and trailing engagement
appear in the top five in every month. Correlated usage features can share
attribution, and the explanation sample evaluates one synthetic development
population. Attributions describe model behaviour without identifying
causal retention interventions.

## Reproduction

Use a Python 3.11–3.13 virtual environment. On macOS, LightGBM needs a
working OpenMP runtime. The measured local run used an OpenBLAS build of NumPy.
Use one numerical thread for reproducible cost comparisons. The archived Linux
benchmark used CPU-only PyTorch and a 20-minute CI job limit. Historical CI
evidence is retained in the private development repository.

```sh
python -m pip install -e '.[dev,benchmark,foundation,research]'
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
python -m ruff check .
python -m pytest -q
python -m pip install optuna==4.6.0 shap==0.49.1
mkdir -p research-output checkpoints
python -m cri.survival_study --output research-output/survival.json
python -m cri.extended_study > research-output/extended_diagnostics.json
python -m cri.final_benchmark --output research-output

HF_HUB_DISABLE_IMPLICIT_TOKEN=1 hf download jingang/TabICL \
  tabicl-classifier-v2-20260212.ckpt --revision 4dcd344ece2c00be9e831fdd35bed57b5ad83e19 \
  --local-dir checkpoints
HF_HUB_DISABLE_IMPLICIT_TOKEN=1 hf download Prior-Labs/TabPFN-v2-clf \
  tabpfn-v2-classifier-v2_default.ckpt --revision 275f19d2add9c2c0de38f9ebaded3856599fa2e7 \
  --local-dir checkpoints
HF_HUB_OFFLINE=1 python -m cri.final_benchmark --mode foundation --output research-output \
  --tabicl-checkpoint checkpoints/tabicl-classifier-v2-20260212.ckpt \
  --tabpfn-v2-checkpoint checkpoints/tabpfn-v2-classifier-v2_default.ckpt
python -m cri.research_figures research-output
```

Use `--development-only` with either benchmark mode to emit only the freeze
manifest. Complete runs write that manifest before generating any final population.
Version pins and cohort design are reproducible. Exact timings and floating-point
ties can vary with the hardware, BLAS and package builds. The diagnostic rerun used
Optuna 4.6.0 and SHAP 0.49.1.
