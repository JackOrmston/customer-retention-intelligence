# Forma dashboard guide

This guide covers Forma v1.2.0.

- **Executive Overview** starts at the latest month. Select an earlier month to
  update snapshot cards, the revenue bridge and the historical end date.
  Toggle MRR or the annualised run rate in the revenue chart.
- **Customer Intelligence** filters active organisations by month, plan and
  tenure. Choose a segment health measure or search by partial organisation ID.
  Select a customer for trailing history. Download the filtered directory or
  use **Reset filters** to restore the defaults. Join-cohort retention follows
  the selected plans and month across all tenures.
- **Churn & Retention Intelligence** starts on the latest snapshot at 20%
  capacity. Switch to historical evaluation for observed three-month outcomes,
  precision and recall. Change outreach capacity to reallocate slots instantly.
  The directory can show prioritised or all eligible accounts. Search narrows
  the directory while keeping the monthly ranking and quota. Select an account
  to inspect signed risk contributions and its history up to the scoring month.
- **Survival & Retention Forecasting** opens on the held-out results. Choose
  **Latest customer forecasts** to compare active plan segments or select an
  individual curve. Values represent the probability of remaining subscribed
  through a given month-end.
- **Model Performance & Research** lets you switch between full and matched
  foundation benchmarks. Select a reliability model or compare populations in
  the corresponding tabs. Expand the experiment registry entries and the
  current reference importance panel for details.
- **Data Quality & Methodology** reconciles raw and cleaned records, explains
  invalid measurements and missing data, and traces the warehouse layers.
  Expand **Field completeness** for every source column.

Current customer forecasts and commercial metrics refer to the independent
synthetic Forma dashboard population. The model comparison and survival
evaluation refer to frozen research cohorts.

[Metric definitions](metric_definitions.md) · [Architecture, model and style](dashboard_design.md)

## Reading values and dates

- In Executive Overview, **Reporting month** selects the month-end cards,
  bridge and plan mix. The cards compare that month with its predecessor.
  **Historical trend range** defaults to all available history. Choose 3, 6 or
  12 months to limit the recurring revenue, customer movement and monthly
  churn charts and their value tables. The reporting month is included. The
  trend caption shows the actual period when less history is available.
- In Customer Intelligence, search with the full organisation ID for a
  single-account directory and CSV. Check the displayed export count before
  downloading. Profile dates show the start and end of the account's recorded
  history. Workspace filters restore their defaults when you return.
- In outreach, read the snapshot date and three-month outcome dates together.
  **Risk distribution counts** gives both groups' counts in each probability
  band. The lowest prioritised score reflects that snapshot and quota. Exact
  score ties are settled in ascending organisation ID order. The account
  explanation starts with observed measurements and their model associations.
  Expand the technical explanation to inspect signed log odds.
- In forecasting, read the account's six-month probability and calendar date
  together. Expand **One-to-six-month forecast values** for all six month ends.
  **Held-out evaluation** shows aggregate outcomes for a separate cohort.
- In Research, open **Calibration** and select a reliability model for the
  chosen benchmark. The diagonal marks agreement between mean predicted
  probability and observed churn. **Calibration bin values** gives the two
  rates and observation count for each displayed point. Lower Brier scores
  indicate smaller mean squared probability errors.
- Open the values expander beside a decision chart with Tab and Enter, then
  read the table. The cohort view includes a join-cohort picker for exact
  numbers and identifies periods that have yet to elapse.
