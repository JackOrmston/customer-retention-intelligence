![Forma — Customer Retention Intelligence by Jack Ormston](assets/banner.svg)

# Customer Retention Intelligence

**[Open the live Forma dashboard](https://forma-retention-intelligence.streamlit.app/)**

Customer Retention Intelligence is a publicly accessible data science portfolio project.
Forma is a fictional B2B collaboration SaaS company. Customer Retention Intelligence
gives its leadership and customer success teams one place to track recurring
revenue, understand customer behaviour and allocate a limited outreach budget.
Customer success teams can compare accounts within a fixed outreach budget and
inspect the revenue exposure, model evidence and data quality behind the ranking.

![Forma executive dashboard showing monthly revenue, customer and churn KPIs](docs/screenshots/executive.png)

[Public Python CI](https://github.com/JackOrmston/customer-retention-intelligence/actions/workflows/ci.yml)

## What changed in v1.2.0

Executive Overview can show the last 3, 6 or 12 months, or all available
history. The range ends at the selected reporting month and applies to the
three trend charts and their value tables. The KPI cards, bridge and plan
breakdown keep their reporting-month scope.

The outreach distribution shows exact probability-band counts, the monthly
quota and the lowest prioritised score for that allocation. Research
calibration uses equal scales and shows the observation count for each
reported bin. Tablet and phone layouts reflow as the space available beside
the sidebar changes. The update also aligns currency, dates and rate
formatting and corrects singular and plural counts.

Keyboard, focus and 200% Chrome zoom checks covered representative controls
and value tables. Line styles and patterns complement colour. Screen-reader
speech and platform navigation remain unverified. The release preserves the
synthetic data, analytical outputs and frozen research findings.

[Historical lookback](docs/screenshots/historical-lookback.png) ·
[Outreach risk distribution](docs/screenshots/risk-distribution.png) ·
[Calibration](docs/screenshots/calibration.png) ·
[Tablet layout](docs/screenshots/tablet-customers.png)

## What changed in v1.1.0

The dashboard explains what each reporting month covers, defines MRR and ARR
alongside the KPIs, and shows signed movements in the revenue bridge.
Customer movements and monthly churn use distinct colours, line patterns and
markers. Keyboard-accessible tables provide the exact values behind key charts.

Customer Intelligence explains filter and CSV scope. Churn pairs explicit
prediction dates with plain-language risk factors, and Survival shows exact
account probabilities at calendar month ends. Research and Data Quality
explain benchmark cohorts, metrics and record reconciliation.

[Customer movements](docs/screenshots/customer-movements.png) ·
[Monthly churn trends](docs/screenshots/monthly-churn-trends.png)

## Explore the application

| Workspace | What you can do |
| --- | --- |
| [Executive Overview](docs/screenshots/executive.png) | Track MRR, ARR run rate and retention across the selected historical range. Reconcile opening MRR to new contracts, cancellations and closing MRR. |
| [Customer Intelligence](docs/screenshots/customers.png) | Filter the active base by month, plan and tenure. Compare customer health and join cohorts, then open individual histories. |
| [Churn & Retention Intelligence](docs/screenshots/churn.png) | Rank three-month churn risk, adjust the monthly outreach quota and assess contracted and probability-weighted exposure. [Customer explanation](docs/screenshots/churn-explanation.png) |
| [Survival & Retention Forecasting](docs/screenshots/survival.png) | Explore one-to-six-month survival forecasts and compare predicted with observed survival on held-out landmarks. |
| [Model Performance & Research](docs/screenshots/research.png) | Compare independent performance, calibration, per-population results, computational costs and experiments. |
| [Data Quality & Methodology](docs/screenshots/quality.png) | Trace raw records through cleaning, missingness checks and point-in-time feature preparation. |

## Run locally

The dashboard uses Python, pandas, NumPy, scikit-learn, Streamlit and Plotly.
Use Python 3.13 and run these commands from the checkout root. Forma generates
its demo data and fits locally, so startup needs no credentials or downloaded
model weights.

```sh
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py --server.address 127.0.0.1 --browser.serverAddress localhost
```

For development, add `python -m pip install -e '.[dev]'`, then run
`python -m ruff check .` and `python -m pytest`. Reproduce the frozen
experiments separately using the [research environment and commands](docs/advanced_ml_research.md).

## Architecture and reproducibility

```mermaid
flowchart LR
    A["Bronze · seeded synthetic records"] --> B["Silver · validated monthly ledger"]
    B --> C["Gold · commercial KPIs and point-in-time features"]
    C --> D["Calibrated churn and landmark survival"]
    C --> E["Forma · Streamlit and Plotly"]
    D --> E
    F["Frozen aggregate research results"] --> E
```

The Forma demo is generated from seed 97. The dashboard reproduces the approved
logistic reference and survival fits from chronological development windows on
seed 73. Fit parameters and preprocessing are learned using development training
data. Churn labels come from the three months after each prediction cutoff,
and a later development window fits the churn sigmoid. Cached inference uses
completed monthly inputs. The research workspace reads checked-in aggregate
results from the five independent synthetic populations.

## Independent research results

CatBoost won the frozen development selection. Logistic regression led the
independent benchmark and is the dashboard reference. The final evaluation used
**18,882 organisation-month observations** from five previously unseen synthetic
populations. These are unweighted means across populations.

| Model | Development AP | Independent AP | ROC-AUC | Precision at 20% | Recall at 20% | Outreach lift | Calibrated Brier |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic regression | 0.1351 | 0.1561 | 0.6450 | 15.44% | 38.62% | 1.93× | 0.0714 |
| Landmark survival | 0.1324 | 0.1439 | 0.6340 | 14.81% | 37.11% | 1.86× | 0.0718 |
| CatBoost | 0.1394 | 0.1412 | 0.6345 | 14.28% | 35.93% | 1.80× | 0.0719 |

The separate matched foundation benchmark favoured logistic regression over
TabPFN v2 and TabICL v2 in the tested CPU configurations. Survival was
underestimated at longer horizons. Conformal prediction reached 88.87% marginal
coverage and 0% churn-class coverage. The two TabM architectures were tested at
a budget of 20 epochs each. Synthetic results quantify performance under these
protocols. Real-world model validity, realised revenue losses and the impact
of outreach remain untested.

## Project background

This independent redevelopment was inspired by Jack Ormston’s 2024 MSc Big Data
dissertation at the University of Stirling. All business records are independently
generated for Forma. The project uses an original synthetic dataset.

- [Dashboard guide](docs/dashboard_user_guide.md), [metric definitions](docs/metric_definitions.md)
  and [dashboard design](docs/dashboard_design.md)
- [Final model selection](docs/final_model_selection.md), [experiment registry](docs/experiment_registry.md)
  and [simulation design](docs/simulation_design.md)
- [Governance](docs/governance.md), [hosting instructions](docs/deployment.md) and [release verification](docs/milestone_05.md)
- [Third-party licences and attribution](docs/dependency_licensing.md)

This repository is an audited release snapshot. Historical CI runs and review
evidence are retained in the private development repository. The public Python CI
validates this snapshot. CRI has no project licence. Upstream dependencies retain
their own terms.
