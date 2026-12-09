# Dashboard design

Forma has six workspaces for leadership, customer success and technical
review. The Executive Overview starts with a monthly snapshot and a revenue
bridge. Customer Intelligence explores why segments differ and how an
organisation's observed behaviour evolves. The churn workspace moves from a
monthly allocation to a ranked directory and model explanation. The remaining
workspaces cover survival forecasts, frozen evidence and data quality.

## Code and data flow

| Layer | Responsibility |
| --- | --- |
| `app.py` and `.streamlit/config.toml` | Workspace navigation, shell and theme |
| `src/cri/dashboard_pages.py` and `dashboard_ui.py` | Page views, filter state, Plotly conventions, formats and CSV downloads |
| `src/cri/dashboard_metrics.py` | Reconciled monthly metrics, snapshot filters and join cohorts |
| `src/cri/dashboard_data.py` | Seeded inputs, data and model caches, score materialisation and separate outcomes |
| `src/cri/dashboard_models.py` | Observable feature assembly, fixed reference fit, calibration, ranking and explanations |
| `src/cri/dashboard_research.py` | Read and aggregate the checked-in research JSON and experiment registry |
| Existing `cri` modules | Simulation, cleaning, trailing features, training preprocessing and discrete-time hazards |

The dashboard runs from a repository checkout. Streamlit caches the cleaned
business data and score tables per process. Fits are lazy and cached as resources.
The scoring cache stores probabilities and public-facing account fields.
Filters use these cached objects. The research page only reads the frozen
evidence and the registry, with an optional current-reference importance view.

## Time and model boundaries

All observation timestamps denote the end of the indexed month. Monthly
features use only observable measurements at that point. The fitting window
on seed 73 ends with March 2024 landmarks, whose full three-month outcomes
occur before July 2024. The approved full-cohort classifier uses the existing
expanded and observed features, the training-only preprocessing pipeline and
a regularisation parameter of `0.00033615658217943465`. A separate logistic
sigmoid with `C=1000` maps clipped raw probability log odds to calibrated
probabilities on January–March 2025 landmarks. July–December 2025 views are
scored on the independent demonstration seed 97. Outcome attachment uses
future events only after scoring, and requires complete three-month follow-up.
The January 2025 survival fit truncates development observations before cutoff.
The research page presents the original independent aggregate benchmark as
checked in during the accepted milestone.

For transformed feature vector _z_, fitted coefficient vector _β_ and training
background mean _μ_, each interventional linear SHAP contribution is
_βⱼ(zⱼ − μⱼ)_. The base is the intercept plus _β·μ_. Their sum reconstructs the
raw log odds, with tests at an absolute tolerance of 1e−12. This background is
the mean over all fit-window rows after preprocessing. Missingness indicators
and one-hot categories have their own terms. Correlated features can split
importance, and interventional values describe the fitted classifier's
associations. The sigmoid acts on the full raw score. Colour and sign in the
explanation refer to raw log-odds contributions.

## Palette and typography

| Role | Treatment |
| --- | --- |
| Primary series, links and selections | Deep teal `#0B7169` |
| Secondary series | Slate `#456379` |
| Cancellations or positive risk contributions | Rust `#A64735` |
| Text | Dark evergreen `#183335` |
| Panels and sidebar | White, pale teal `#F0F5F4` and `#EAF2F0` |
| Type | Streamlit sans-serif and system UI for charts, with tabular measures and compact units |

Chart axes, legends, contributor signs and metric labels carry meaning alongside
colour. Dates and units are explicit. Pounds represent contracted recurring
revenue, and percentage-point changes use `pp`. The customer directory uses
native sortable tables. Hover exposes Plotly values, while tables retain raw
readings and missing values. Screenshots were captured on the local synthetic
workspace. The existing research banner is retained in the portfolio README.

## Reporting scope and chart access

The executive reporting month drives the month-end cards, bridge, plan mix
and trend endpoint. Customer month, plans and tenure filter the active
snapshot. A directory search changes selectable profiles and exported rows.
Cohorts use month and plans. Profile history uses all available observations
for the chosen account through the selected reporting month. Streamlit's
workspace-local widget lifecycle restores defaults after a workspace change.

The presentation derives reporting and forecast calendar dates from the
underlying month index. The account explanation uses the signed terms from
the existing fitted reference model. Observed engagement change is read from
the account history so an unknown comparison is distinguishable from the
model's zero-filled input. The research cohorts and model outputs remain
versioned in their existing results files.

For key decision charts, named expanders contain native tables. The cohort
data view shows one cohort at a time. The outreach chart and table share the
same explicit bins. The executive charts pair solid circles with dotted diamonds.
See [customer movements](screenshots/customer-movements.png) and
[monthly churn trends](screenshots/monthly-churn-trends.png).

## v1.2.0 dashboard refinements

The Executive Overview applies the historical lookback after resolving the
selected and preceding reporting snapshots. The three trends and their value
tables use an inclusive calendar window through the reporting month. The
acquisition caption names the overlap between that window and the synthetic
generator's final three months.

The risk distribution derives its counts and lowest prioritised score from
the existing monthly ranking. Capacity is rounded down to whole-account
slots, with exact-score ties settled in ascending organisation ID order. A
split tie is disclosed beside the chart. The displayed minimum is specific
to that snapshot and allocation, and appears only when the quota selects an
account.

Reliability bins continue to pool the frozen benchmark outputs by observation
count. The presentation shows bins supported by at least 50 observations,
uses the same probability extent and unit scale on both axes, and exposes
each displayed point in a native table.
