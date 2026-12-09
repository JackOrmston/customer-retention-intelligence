# Forma dashboard guide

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
  bridge and plan mix. Trends start with the first observation and run through
  that month. The selected month is compared with its predecessor on the cards.
  The trend caption shows the actual plotted period.
- In Customer Intelligence, search with the full organisation ID for a
  single-account directory and CSV. Check the displayed export count before
  downloading. Profile dates show the start and end of the account's recorded
  history. Workspace filters restore their defaults when you return.
- In outreach, read the snapshot date and three-month outcome dates together.
  The account explanation starts with observed measurements and their model
  associations. Expand the technical explanation to inspect signed log odds.
- In forecasting, read the account's six-month probability and calendar date
  together. Expand **One-to-six-month forecast values** for all six month ends.
  **Held-out evaluation** shows aggregate outcomes for a separate cohort.
- Open the values expander beside a decision chart with Tab and Enter, then
  read the table. The cohort view includes a join-cohort picker for exact
  numbers and identifies periods that have yet to elapse.
