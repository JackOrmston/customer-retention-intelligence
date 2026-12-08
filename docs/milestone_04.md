# Milestone 04 completion report

The Forma dashboard delivers six Streamlit workspaces for recurring revenue,
customer intelligence, churn triage, retention forecasting, research evidence
and data quality. Historical review evidence is retained privately.

## Deliverables

- Reconciled MRR movements, annualised run rate, customer counts, monthly churn
  and opening-base retention. The simulator uses fixed prices, plans and seats.
- Filtered customer segments, searchable directories, cohort retention,
  downloadable data and account-level engagement, satisfaction, support,
  adoption and revenue histories.
- Three-month calibrated logistic scores for active accounts, selectable
  outreach quotas, probability-weighted MRR exposure and exact linear feature
  contributions. Historical observed outcomes attach after scoring. Recent
  snapshots remain usable without label follow-up.
- Six-horizon discrete-time landmark survival, with observed versus predicted
  held-out survival, horizon metrics, segment means and individual forecasts.
- Frozen full-cohort and matched foundation results, calibration, fit and
  inference timing, seed stability, bootstrap intervals and all 17 experiments.
  CatBoost retains the development selection and logistic regression is the
  more successful independent comparator and dashboard reference.
- Bronze-to-silver-to-gold data traceability with duplicate, invalid, missing,
  row-count and quarantine checks.

## Verification

Ruff passed and all 27 tests passed in a clean dashboard environment without
optional research packages. The pre-existing survival protocol test emitted a
pandas/NumPy deprecation warning. Tests cover movement reconciliation, cohort denominators,
as-of feature invariance, outcome availability, calibration, quota ties and
boundary cases, exposure, survival, explanation additivity, frozen result
loading, and navigation through all six pages with Streamlit AppTest.

Chrome was used to launch and inspect all six pages at 1440 × 1000, with a
1280 × 800 laptop layout check. Browser interactions covered navigation,
historical risk, zero outreach capacity, customer search and reset, CSV download,
and the latest survival forecast tab. Visual fixes included shorter KPI
labels, clearer negative changes, wider customer plan filters and removal of
redundant chart legends. Legends sit above plotted data.

[Executive](screenshots/executive.png) · [Customers](screenshots/customers.png) ·
[Churn](screenshots/churn.png) · [Explanation detail](screenshots/churn-explanation.png) ·
[Survival](screenshots/survival.png) · [Research](screenshots/research.png) ·
[Quality](screenshots/quality.png)

### Performance

A fresh local Streamlit process was profiled with headless Chrome on Apple
Silicon, macOS 26.5.2, Python 3.13.5 and one numerical thread. The times
measure navigation to ready page content and plotted output, before screenshot
delays. These are local observations from one cold browser pass. They exclude
dependency installation and provide no estimate of public-host concurrency.

| Operation | Elapsed |
| --- | ---: |
| First Executive Overview, including synthetic ledger preparation | 2.74 s |
| First Churn workspace, including reference fitting, calibration and scores | 2.21 s |
| First Survival workspace, including hazard fitting and curves | 0.89 s |
| Warm historical-risk view change | 0.30 s |
| Warm outreach adjustment to zero | 0.09 s |

## Implementation files

| Scope | Files |
| --- | --- |
| App and styling | `app.py`, `.streamlit/config.toml`, `pyproject.toml` |
| Dashboard logic | `src/cri/dashboard_data.py`, `dashboard_metrics.py`, `dashboard_models.py`, `dashboard_pages.py`, `dashboard_research.py`, `dashboard_ui.py` |
| Verification | `tests/test_dashboard_analytics.py`, `tests/test_dashboard_app.py` |
| Portfolio and release | `README.md`, `.gitignore`, `docs/architecture.md`, this report, four supporting guides and the seven figures in `docs/screenshots/` |

## Hand-off

From the repository root, install with `python -m pip install -e .` in a virtual
environment and start with `python -m streamlit run app.py --server.address
127.0.0.1`. The [dashboard guide](dashboard_user_guide.md) explains each view.
[Model and design documentation](dashboard_design.md) records the fit,
calibration, attribution background and technical boundaries.

The [deployment guide](deployment.md) describes the dashboard-only runtime.
Synthetic outcomes, fixed contracts and the survival model’s longer-horizon
underestimation limit the claims that can be made from the demo.
