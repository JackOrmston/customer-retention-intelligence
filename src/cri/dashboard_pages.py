"""The six Forma workspaces, with shared filters and visual conventions."""

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from cri.dashboard_data import (
    load_business,
    load_inference,
    load_reference,
    load_risk_scores,
    load_survival_curves,
    observed_outcomes,
)
from cri.dashboard_metrics import active_customers, cohort_retention
from cri.dashboard_models import prioritise
from cri.dashboard_research import (
    MODEL_NAMES,
    comparison,
    experiment_registry,
    read_result,
    reliability,
)
from cri.dashboard_ui import (
    LABELS,
    PALETTE,
    PLAN_COLORS,
    RUST,
    TEAL,
    chart,
    count,
    download,
    line,
    month_select,
    page_heading,
    percent,
    pounds,
    profile_history,
    table,
)


def executive() -> None:
    page_heading("Executive Overview", "Recurring revenue and customer movements for Forma.")
    data = load_business()
    selected = month_select(data.metrics.month)
    metrics = data.metrics.loc[data.metrics.month.le(selected)]
    current = metrics.iloc[-1]
    previous = metrics.iloc[-2] if len(metrics) > 1 else None
    for group in [
        [
            ("Closing MRR", "mrr", pounds), ("Annualised run rate", "arr", pounds),
            ("Active organisations", "customers", count), ("New organisations", "new_customers", count),
        ],
        [
            ("Cancellations", "cancellations", count),
            ("Customer churn", "customer_churn_rate", percent),
            ("Revenue churn", "revenue_churn", percent),
            ("Customer retention", "customer_retention", percent),
        ],
    ]:
        for col, (label, field, fmt) in zip(st.columns(4), group):
            value = current[field]
            delta = None
            if previous is not None and pd.notna(value) and pd.notna(previous[field]):
                change = value - previous[field]
                delta = f"{change * 100:+.1f} pp" if fmt is percent else (
                    f"{'+' if change > 0 else '-' if change < 0 else ''}{fmt(abs(change))}"
                )
            col.metric(
                label, fmt(value), delta,
                delta_color="inverse" if field in {
                    "cancellations", "customer_churn_rate", "revenue_churn"
                } else "normal",
            )
    st.caption(f"Gross revenue retention {percent(current.revenue_retention)}. KPI changes are "
               "versus the preceding month.")
    left, right = st.columns(2)
    with left:
        series = st.radio("Recurring revenue", ["MRR", "ARR run rate"], horizontal=True)
        field = {"MRR": "mrr", "ARR run rate": "arr"}[series]
        chart(line(metrics, "month", field, markers=True).update_yaxes(title=f"{series} (£)"))
    with right:
        st.markdown("**MRR bridge**")
        chart(go.Figure(go.Waterfall(
            x=["Opening", "New", "Cancelled", "Closing"],
            y=[current.opening_mrr, current.new_mrr, -current.lost_mrr, 0],
            measure=["absolute", "relative", "relative", "total"], textposition="outside",
            showlegend=False,
            text=[pounds(v) for v in [
                current.opening_mrr, current.new_mrr, current.lost_mrr, current.mrr
            ]],
            increasing={"marker": {"color": TEAL}}, decreasing={"marker": {"color": RUST}},
            totals={"marker": {"color": "#456379"}},
        )).update_yaxes(title="MRR (£)", tickprefix="£"))
    left, right = st.columns(2)
    with left:
        st.markdown("**Customer movements**")
        movements = metrics.rename(columns={"new_customers": "New", "cancellations": "Cancelled"})
        chart(line(movements, "month", ["New", "Cancelled"]).update_yaxes(title="Organisations"))
    with right:
        st.markdown("**Closing MRR by plan**")
        closing = data.silver.loc[data.silver.month.eq(selected) & ~data.silver.cancelled]
        plans = closing.groupby("plan", as_index=False).contracted_mrr.sum()
        chart(px.bar(plans, x="plan", y="contracted_mrr", color="plan", labels=LABELS,
                     color_discrete_map=PLAN_COLORS).update_layout(showlegend=False))
    st.markdown("**Monthly churn trends**")
    trends = metrics.rename(columns={
        "customer_churn_rate": "Customer churn", "revenue_churn": "Revenue churn"
    })
    chart(line(trends, "month", ["Customer churn", "Revenue churn"]).update_yaxes(
        title="Monthly rate"), percent_axis="y")
    with st.expander("Metric definitions"):
        st.markdown(
            "Closing MRR sums active recurring contracts. ARR is 12 times closing MRR. "
            "Customer churn uses opening organisations plus new joins. Customer and revenue "
            "retention track only the opening base. Revenue churn is the share of opening "
            "MRR cancelled, and gross revenue retention is its complement. Rates with an "
            "empty denominator display a dash. Plans and prices remain fixed for each "
            "organisation in the simulator."
        )


def reset_customer_filters() -> None:
    for key in ("customer_month", "customer_plans", "customer_tenure", "customer_search"):
        st.session_state.pop(key, None)


def customers() -> None:
    page_heading("Customer Intelligence", "Segment engagement, product use and customer health.")
    rows = load_business().silver
    date_col, plan_col, tenure_col, reset_col = st.columns(
        [1.1, 1.65, 1.15, .8], vertical_alignment="bottom"
    )
    with date_col:
        month = month_select(rows.month, key="customer_month")
    plans = plan_col.multiselect(
        "Subscription plans", sorted(rows.plan.unique()),
        default=sorted(rows.plan.unique()), key="customer_plans"
    )
    max_tenure = int(rows.tenure_months.max())
    tenure = tenure_col.slider(
        "Tenure (months)", 1, max_tenure, (1, max_tenure), key="customer_tenure"
    )
    reset_col.button("Reset filters", on_click=reset_customer_filters)
    snapshot = active_customers(rows, month, plans, tenure)
    if snapshot.empty:
        st.info("No active organisations match these filters.")
    else:
        snapshot["engagement"] = snapshot.active_users / snapshot.seats
        for col, (label, value) in zip(st.columns(4), [
            ("Active organisations", count(len(snapshot))),
            ("Licensed seats", count(snapshot.seats.sum())),
            ("Observed active users", count(snapshot.active_users.sum(min_count=1))),
            ("Mean engagement", percent(snapshot.engagement.mean())),
        ]):
            col.metric(label, value)
        st.caption(f"Usage measured for {snapshot.active_users.notna().sum():,} of "
                   f"{len(snapshot):,} organisations. Engagement is the mean of "
                   "observed organisation-level active users divided by licensed seats.")
        left, right = st.columns(2)
        with left:
            st.markdown("**Organisations by plan**")
            plans_count = snapshot.groupby("plan", as_index=False).size()
            chart(px.bar(plans_count, x="plan", y="size", color="plan",
                         labels={"size": "Organisations", "plan": "Plan"},
                         color_discrete_map=PLAN_COLORS))
        with right:
            st.markdown("**Tenure distribution**")
            chart(px.histogram(snapshot, x="tenure_months", nbins=18,
                               labels=LABELS, color_discrete_sequence=PALETTE))
        fields = [
            "engagement", "features_adopted", "satisfaction_score", "onboarding_completion",
            "support_tickets", "open_tickets", "payment_failed",
        ]
        st.subheader("Segment health")
        field = st.selectbox("Segment measure", fields, format_func=LABELS.get)
        groups = snapshot.groupby("plan")[field].agg(["mean", "count"]).reset_index()
        chart(px.bar(groups, x="plan", y="mean", color="plan", hover_data=["count"],
                     labels={"mean": f"Mean {LABELS[field].lower()}", "plan": "Plan",
                             "count": "Observed organisations"},
                     color_discrete_map=PLAN_COLORS),
              percent_axis="y" if field in {
                  "engagement", "onboarding_completion", "payment_failed"
              } else "")
        st.subheader("Customer directory")
        query = st.text_input("Search organisation ID", key="customer_search").strip()
        directory = snapshot.loc[
            snapshot.organisation_id.str.contains(query, case=False, regex=False)
        ]
        if directory.empty:
            st.info("No organisations match that search.")
        else:
            fields = ["organisation_id", "plan", "tenure_months", "seats", "active_users",
                      "contracted_mrr", *fields]
            table(directory[fields])
            download(directory[fields], "customers")
            customer = st.selectbox("Customer profile", sorted(directory.organisation_id))
            history = rows.loc[rows.organisation_id.eq(customer) & rows.month.le(month)].copy()
            profile_history(history.assign(engagement=history.active_users / history.seats))
    st.subheader("Customer cohort retention")
    st.caption("Monthly join cohorts for the selected plans, through the observation month. "
               "Tenure filtering applies to the current snapshot only.")
    cohorts = cohort_retention(rows, month, plans)
    if cohorts.empty:
        st.info("No join cohorts are available for these plans.")
    else:
        chart(px.imshow(
            cohorts, x=cohorts.columns, y=cohorts.index.strftime("%Y-%m"),
            aspect="auto", zmin=0, zmax=1,
            labels={"x": "Months since joining (1 = join month)", "y": "Join cohort",
                    "color": "Active"},
            color_continuous_scale=["#EFF6F4", "#0B7169"],
        ).update_coloraxes(colorbar_tickformat=".0%"), height=460)


def churn() -> None:
    page_heading("Churn & Retention Intelligence",
                 "Prioritise monthly outreach using calibrated three-month churn probabilities.")
    ledger = load_business().silver
    scores = load_risk_scores()
    historical = scores.month.le(ledger.month.max() - pd.DateOffset(months=3))
    with st.container(horizontal=True, vertical_alignment="bottom"):
        mode = st.radio("View", ["Recent snapshots", "Historical evaluation"], horizontal=True)
        is_historical = mode == "Historical evaluation"
        eligible = scores.loc[historical if is_historical else ~historical]
        month = month_select(eligible.month, "Prediction month", key=f"risk_{is_historical}")
        capacity = st.slider("Monthly outreach capacity (%)", 0, 100, 20, step=1)
    if eligible.empty or month is None:
        st.info("No prediction months are available in this view.")
        return
    ranked = prioritise(eligible.loc[eligible.month.eq(month)], capacity)
    if is_historical:
        ranked["observed_churn"] = observed_outcomes(ledger, ranked)
        st.caption("Held-out historical scores on the Forma demo population. Observed outcomes "
                   "are joined after scoring. Fixed benchmark results are in Model Performance.")
    else:
        st.caption("Simulated predictions for recent completed snapshots. Full three-month "
                   "follow-up is unavailable.")
    selected = ranked.loc[ranked.prioritised]
    for col, (label, value) in zip(st.columns(4), [
        ("Eligible organisations", count(len(ranked))),
        ("Outreach slots", count(len(selected))),
        ("Prioritised contracted MRR", pounds(selected.contracted_mrr.sum())),
        ("Probability-weighted MRR", pounds(selected.weighted_mrr.sum())),
    ]):
        col.metric(label, value)
    st.caption("Weighted exposure sums predicted probability × contracted MRR across "
               "prioritised organisations. Both figures describe exposure. Realised losses "
               "and the impact of outreach remain unknown.")
    if is_historical:
        events = int(ranked.observed_churn.sum())
        captured = int(selected.observed_churn.sum())
        precision = captured / len(selected) if len(selected) else np.nan
        recall = captured / events if events else np.nan
        st.caption(f"Observed churn {events:,} · Outreach precision {percent(precision)} · "
                   f"Outreach recall {percent(recall)}")
    left, right = st.columns([3, 2])
    with left:
        st.markdown("**Risk distribution**")
        chart(px.histogram(
            ranked, x="probability", color=ranked.prioritised.map({True: "Prioritised", False: "Other"}),
            nbins=24, labels=LABELS, color_discrete_map={"Prioritised": TEAL, "Other": "#829599"},
        ), percent_axis="x")
    with right:
        st.markdown("**Monthly allocation**")
        st.markdown(
            "The reference model ranks active accounts across all plans. Slots are rounded "
            "down and ties use the organisation ID. Searching the directory leaves the full "
            "monthly allocation intact."
        )
        st.progress(len(selected) / len(ranked), text=f"{len(selected):,} accounts prioritised")
    st.subheader("Risk directory")
    list_left, list_right = st.columns(2)
    subset = list_left.radio("Directory scope", ["Prioritised", "All eligible"], horizontal=True)
    query = list_right.text_input("Search organisation ID", key="risk_search").strip()
    shown = selected if subset == "Prioritised" else ranked
    shown = shown.loc[shown.organisation_id.str.contains(query, case=False, regex=False)]
    columns = ["rank", "organisation_id", "plan", "probability", "contracted_mrr",
               "weighted_mrr", "prioritised"]
    if is_historical:
        columns.append("observed_churn")
    if shown.empty:
        st.info("No customers match the directory selection. Choose All eligible to see "
                "accounts outside the outreach quota.")
        return
    table(shown[columns])
    download(shown[columns], "risk")
    customer = st.selectbox("Explain customer risk", shown.organisation_id.tolist())
    scored = ranked.loc[ranked.organisation_id.eq(customer)].iloc[0]
    inference = load_inference()
    feature = inference.loc[inference.month.eq(month) & inference.organisation_id.eq(customer)]
    baseline, attribution = load_reference().explain(feature)
    contribution = attribution.iloc[0].sort_values()
    drivers = pd.concat([contribution[contribution.lt(0)].head(5),
                         contribution[contribution.gt(0)].tail(5)]).sort_values()
    st.subheader(f"{customer} · {scored.probability:.1%} calibrated risk")
    chart(px.bar(
        x=drivers.values, y=[feature_name(name) for name in drivers.index], orientation="h",
        color=np.where(drivers.gt(0), "Raises risk", "Lowers risk"),
        color_discrete_map={"Raises risk": RUST, "Lowers risk": TEAL},
        labels={"x": "Contribution to raw log odds", "y": "", "color": ""},
    ), height=335)
    st.caption(f"Raw model log odds {baseline + contribution.sum():+.3f} · Training background "
               f"{baseline:+.3f}. The chart shows the largest positive and negative terms. "
               "All terms sum with the background to reconstruct the raw score. A separate "
               "sigmoid fitted on later development data produces the displayed probability. "
               "These are model associations.")
    with st.expander("All transformed feature contributions"):
        table(contribution.rename("Raw log-odds contribution").rename(index=feature_name)
              .rename_axis("Feature").reset_index())
    history = ledger.loc[ledger.organisation_id.eq(customer) & ledger.month.le(month)]
    profile_history(history.assign(engagement=history.active_users / history.seats))


def feature_name(name: str) -> str:
    raw = name.removeprefix("numeric__").removeprefix("plan__")
    if raw.startswith("missingindicator_"):
        return f"Missing {feature_name(raw.removeprefix('missingindicator_'))}"
    return LABELS.get(raw, raw.replace("_", " ").capitalize())


@st.cache_data(show_spinner=False)
def saved_result(name: str) -> dict:
    return read_result(name)


def survival() -> None:
    page_heading("Survival & Retention Forecasting",
                 "Estimate the probability that an active organisation remains subscribed "
                 "at each of the next six month ends.")
    result = saved_result("survival")
    horizons = pd.DataFrame(result["horizons"])
    evaluated = horizons.rename(columns={
        "mean_survival": "Predicted survival", "observed_survival": "Observed survival",
    })
    latest = load_survival_curves()
    evaluation, snapshot = st.tabs(["Held-out evaluation", "Latest customer forecasts"])
    with evaluation:
        cols = st.columns(3)
        cols[0].metric("Held-out landmarks", count(horizons.rows.iloc[0]))
        cols[1].metric("Observed at six months", percent(evaluated["Observed survival"].iloc[-1]))
        cols[2].metric("Predicted at six months", percent(evaluated["Predicted survival"].iloc[-1]))
        st.markdown("**Observed and predicted survival**")
        chart(line(
            evaluated, "horizon", ["Observed survival", "Predicted survival"], markers=True,
        ).update_xaxes(title="Months from landmark", dtick=1).update_yaxes(
            title="Survival probability"), percent_axis="y", height=330)
        st.caption("The research model increasingly underestimated survival beyond three months. "
                   "Every horizon uses the same 6,915 held-out development landmarks with six "
                   "months of administrative follow-up.")
        table(evaluated.rename(columns={
            "horizon": "Months", "rows": "Landmarks", "roc_auc": "ROC-AUC",
            "average_precision": "Average precision", "brier": "Brier", "prevalence": "Churn rate",
        }).round(4), height=252)
    with snapshot:
        st.caption("Simulated conditional forecasts for active organisations at the latest "
                   "completed month. Forecasts describe month-end survival probabilities.")
        plans = st.multiselect("Forecast plans", sorted(latest.plan.unique()),
                              default=sorted(latest.plan.unique()))
        view = latest.loc[latest.plan.isin(plans)]
        if view.empty:
            st.info("Select a subscription plan to see forecasts.")
        else:
            horizon_columns = list(range(1, 7))
            means = view.groupby("plan")[horizon_columns].mean().T.rename_axis("Horizon")
            st.markdown("**Mean forecast by plan**")
            counts = view.plan.value_counts().to_dict()
            means = means.rename(columns=lambda name: f"{name.title()} ({counts[name]:,})")
            chart(line(means.reset_index(), "Horizon", means.columns, markers=True)
                  .update_xaxes(title="Months from landmark", dtick=1)
                  .update_yaxes(range=[0, 1.02], title="Mean survival"), percent_axis="y")
            customer = st.selectbox("Forecast customer", sorted(view.organisation_id))
            curve = view.set_index("organisation_id").loc[customer, horizon_columns]
            st.markdown(f"**{customer} survival forecast**")
            series = curve.rename_axis("Horizon").rename("Survival probability").reset_index()
            chart(line(series, "Horizon", "Survival probability", markers=True)
                  .update_xaxes(title="Months from landmark", dtick=1)
                  .update_yaxes(range=[0, 1.02]), percent_axis="y")
            st.caption("Plan curves average the active organisations in each selected plan. "
                       "The groups differ in customer composition. Hazards use the same "
                       "month-end measurements across all six steps and account for "
                       "administrative censoring during training.")


def benchmark_panel(result: dict) -> None:
    summary, per_seed = comparison(result)
    n = sum(population["rows"] for population in result["populations"])
    selected = MODEL_NAMES[result["selection"]]
    leader = summary.Model.iloc[0]
    cols = st.columns(3)
    cols[0].metric("Independent observations", count(n))
    cols[1].metric("Development selection", selected)
    cols[2].metric("Independent AP leader", leader)
    overview, calibration, stability = st.tabs(["Comparison", "Calibration", "Population stability"])
    with overview:
        fig = px.bar(
            summary, x="Average precision", y="Model", orientation="h",
            error_x=summary["AP CI high"] - summary["Average precision"],
            error_x_minus=summary["Average precision"] - summary["AP CI low"],
        ).update_traces(marker_color=np.where(
            summary.Model.eq("Logistic regression"), TEAL, "#829599"
        )).update_yaxes(autorange="reversed")
        chart(fig, height=max(295, 35 * len(summary)))
        st.caption("Horizontal intervals are 95% organisation-bootstrap intervals, conditional "
                   "on the fixed populations and fits. Values are unweighted means across seeds.")
        st.markdown("**Discrimination and outreach**")
        table(summary[[
            "Model", "Development AP", "Average precision", "ROC-AUC", "Precision @ 20%",
            "Recall @ 20%", "Lift @ 20%", "Paired CI low", "Paired CI high",
        ]].round(4), height=max(150, 36 * len(summary) + 36))
        st.caption("Paired bounds are the AP difference versus logistic regression. Outreach "
                   "uses raw scores and a fixed, rounded-down monthly quota per population.")
        st.markdown("**Computational efficiency**")
        table(summary[["Model", "Fit (ms)", "Inference (ms)"]].round(2),
              height=max(150, 36 * len(summary) + 36))
        st.caption(f"Reported CPU timings include preprocessing. Inference is averaged across "
                   f"populations. Process peak RSS was {result['process_peak_rss_mib']:,.0f} MiB.")
    with calibration:
        label = st.selectbox("Reliability model", summary.Model, key=f"reliability_{result['mode']}")
        key = next(key for key in result["candidates"] if MODEL_NAMES.get(key, key) == label)
        pooled = reliability(result, key)
        fig = line(pooled, "mean_probability", "event_rate", color="Stage", markers=True)
        extent = max(pooled[["mean_probability", "event_rate"]].max().max(), .1)
        fig.add_scatter(x=[0, extent], y=[0, extent], mode="lines", name="Perfect calibration",
                        line={"dash": "dash", "color": "#526468"})
        chart(fig.update_xaxes(title="Mean probability").update_yaxes(title="Observed churn"),
              percent_axis="xy", height=335)
        st.caption("Pools reliability bins by observation count across seeds. Bins with fewer "
                   "than 50 observations are omitted.")
        table(summary[["Model", "Raw Brier", "Calibrated Brier", "Calibrated log loss"]]
              .round(4), height=max(150, 36 * len(summary) + 36))
    with stability:
        chosen = st.multiselect(
            "Models to compare", summary.Model, default=summary.Model.iloc[:3].tolist(),
            key=f"stability_{result['mode']}",
        )
        if not chosen:
            st.info("Select a model to view its results across populations.")
        else:
            chart(line(per_seed.loc[per_seed.Model.isin(chosen)], "Population",
                       "Average precision", color="Model", markers=True), height=335)
            table(per_seed.loc[per_seed.Model.isin(chosen)].round(4))


def research() -> None:
    page_heading("Model Performance & Research",
                 "Frozen experiments, independent validation and model diagnostics.")
    st.info("CatBoost won the prospective development selection. Logistic regression led "
            "the five independent populations and serves as the dashboard reference.")
    cohort = st.radio("Benchmark cohort", ["Full cohort", "Matched foundation cohort"],
                      horizontal=True)
    name = "full_benchmark" if cohort == "Full cohort" else "foundation_benchmark"
    if cohort == "Matched foundation cohort":
        st.caption("Matched comparison on shared label-blind samples of 512 test rows per "
                   "population, using a 768-row training context.")
    benchmark_panel(saved_result(name))
    st.subheader("Explainability")
    diagnostics = saved_result("extended_diagnostics")
    source = pd.Series(diagnostics["shap_mean_absolute"], dtype=float)
    source = source.loc[source.nlargest(12).index].sort_values()
    st.markdown("**Historical research SHAP**")
    chart(px.bar(
        x=source.values, y=[feature_name(name) for name in source.index], orientation="h",
        labels={"x": "Mean absolute SHAP (raw log odds)", "y": ""},
        color_discrete_sequence=[TEAL],
    ), height=355)
    st.caption("EXP-016 used a historical model fit and a 500-row background. Forma customer "
               "explanations use the current dashboard model and its training background.")
    with st.expander("Current reference model importance"):
        features = load_inference()
        latest = features.loc[features.month.eq(features.month.max())]
        _, attributions = load_reference().explain(latest)
        importance = attributions.abs().mean().nlargest(12).sort_values()
        chart(px.bar(
            x=importance.values, y=[feature_name(name) for name in importance.index],
            orientation="h", color_discrete_sequence=[TEAL],
            labels={"x": "Latest snapshot mean absolute contribution", "y": ""},
        ), height=355)
    st.subheader("Findings and limitations")
    conformal = diagnostics["conformal"]
    st.markdown(
        f"Conformal prediction reached **{conformal['coverage']:.2%} marginal coverage** and "
        f"**{conformal['by_class']['1']['coverage']:.0%} churn-class coverage**. "
        "Customer triage uses calibrated probabilities. TabM results apply to "
        "the two tested 20-epoch configurations. TabPFN 3.5 was excluded under its weight "
        "licence. The synthetic benchmark supports comparison under the frozen design. "
        "Real-world calibration, performance and retention intervention effects remain "
        "unverified."
    )
    st.subheader("Experiment registry")
    for title, outcome in experiment_registry():
        with st.expander(title):
            st.markdown(outcome)


def quality() -> None:
    page_heading("Data Quality & Methodology",
                 "Trace Forma’s indicators and model inputs back to the generated ledger.")
    data = load_business()
    report = data.quality
    for col, (label, value) in zip(st.columns(4), [
        ("Bronze records", report["input_rows"]), ("Silver records", report["output_rows"]),
        ("Duplicates removed", report["duplicates_removed"]),
        ("Quarantined records", report["quarantined_rows"]),
    ]):
        col.metric(label, count(value))
    st.caption("Bronze records reconcile to silver records plus removed duplicates and "
               "quarantined rows. Invalid measurements remain as missing values on otherwise "
               "valid customer records.")
    left, right = st.columns([2, 3])
    with left:
        st.markdown("**Validation checks**")
        table(pd.DataFrame([
            ("Invalid usage values repaired", report["invalid_usage"]),
            ("Invalid support values repaired", report["invalid_tickets"]),
            ("Unknown usage after cleaning", report["missing_usage"]),
            ("Unknown support after cleaning", report["missing_tickets"]),
        ], columns=["Check", "Records"]), height=182)
    with right:
        st.markdown("**Missing measurements**")
        completeness = data.completeness
        affected = completeness.loc[completeness[["Raw missing", "Clean missing"]].sum(axis=1).gt(0)]
        long = affected.melt("Field", value_vars=["Raw missing", "Clean missing"],
                             var_name="Layer", value_name="Measurements")
        chart(px.bar(long, x="Field", y="Measurements", color="Layer", barmode="group",
                     color_discrete_sequence=PALETTE), height=238)
    with st.expander("Field completeness"):
        table(data.completeness.assign(
            **{"Clean completeness": data.completeness["Clean completeness"].map(percent)}
        ))
    st.subheader("Processing architecture")
    bronze, silver, gold = st.columns(3)
    for holder, title, body in [
        (bronze, "Bronze · synthetic source",
         ("Seeded organisations, fixed-price subscriptions and monthly observations. "
         "Controlled corruption adds source defects.")),
        (silver, "Silver · validated ledger",
         ("Standardise plans and types, deduplicate, quarantine conflicting keys and "
         "preserve unknown measurements.")),
        (gold, "Gold · serving views",
         ("Build reconciled metrics and trailing features. Attach future outcomes only "
         "in training and evaluation.")),
    ]:
        with holder.container(border=True):
            st.markdown(f"**{title}**")
            st.write(body)
    st.subheader("Methodology")
    st.markdown(
        "**Measurements.** Zero active users or tickets represent observed zeros. Missing "
        "values remain unknown in the dashboard aggregates. Numeric model pipelines impute "
        "training medians and include fitted missing indicators. The frozen engagement-change "
        "feature fills unknown change with zero and includes recent observation-count features.\n\n"
        "**Time boundaries.** Monthly features use known measurements at the end of the indexed "
        "month. Future labels start in the following month, and calibration uses later, "
        "embargoed development snapshots. Survival follows each active landmark through "
        "cancellation or administrative censoring.\n\n"
        "**Evaluation.** Forma views are seeded independently from model training and from the "
        "five fixed research populations. Frozen research results stay fixed when dashboard "
        "filters change. Synthetic behaviours, fixed contracts and simulated missingness "
        "constrain what generalises to real businesses."
    )
