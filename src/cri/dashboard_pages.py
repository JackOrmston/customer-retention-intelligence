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
from cri.dashboard_models import HORIZON, prioritise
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
    SLATE,
    TEAL,
    chart,
    count,
    counted,
    date_label,
    download,
    exact_values,
    line,
    month_end,
    month_select,
    page_heading,
    percent,
    percentage_points,
    pounds,
    profile_history,
    signed_pounds,
    table,
)
from cri.survival_study import MAX_HORIZON

NEW_CUSTOMERS = "#2F7068"
CANCELLATIONS = "#C44E52"
REVENUE_CHURN = "#7562A8"
HISTORY_RANGES = {"All available history": None, "Last 3 months": 3,
                  "Last 6 months": 6, "Last 12 months": 12}
PROBABILITY_BANDS = [f"{start}–<{start + 10}%" for start in range(0, 90, 10)] + ["90–100%"]


def executive() -> None:
    page_heading("Executive Overview", "Recurring revenue and customer movements for Forma.")
    data = load_business()
    selected = month_select(data.metrics.month)
    history = data.metrics.loc[data.metrics.month.le(selected)]
    current = history.iloc[-1]
    previous = history.iloc[-2] if len(history) > 1 else None
    st.caption(f"KPIs, the MRR bridge and closing MRR by plan reflect {selected:%B %Y} "
               "at month end. Historical charts include observations through this month.")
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
                delta = percentage_points(change) if fmt is percent else (
                    signed_pounds(change) if fmt is pounds else
                    f"{'+' if change > 0 else '−' if change < 0 else ''}{count(abs(change))}"
                )
            col.metric(
                label, fmt(value), delta,
                delta_color="inverse" if field in {
                    "cancellations", "customer_churn_rate", "revenue_churn"
                } else "normal",
            )
    st.caption(f"Gross revenue retention {percent(current.revenue_retention)}. KPI changes are "
               "versus the preceding month. Rate changes use percentage points (pp).")
    st.caption("Monthly recurring revenue (MRR) is the monthly value of active subscriptions. "
               "The annual recurring revenue (ARR) run rate is 12 × closing MRR. "
               "It annualises the current balance and represents neither actual annual "
               "revenue nor a forecast.")
    lookback = HISTORY_RANGES[st.selectbox("Historical trend range", HISTORY_RANGES, width=260)]
    metrics = history if lookback is None else history.loc[
        history.month.ge(selected - pd.DateOffset(months=lookback - 1))
    ]
    first_month = metrics.month.iloc[0]
    period = f"{selected:%B %Y}" if first_month == selected else (
        f"{first_month:%B %Y} – {selected:%B %Y}"
    )
    st.caption(f"Historical trend period: {period}. This range applies to recurring revenue, "
               "customer movements and monthly churn.")
    cutoff = month_end(data.metrics.month.max(), -2).to_period("M").start_time
    acquisition_free = metrics.loc[metrics.month.ge(cutoff), "month"]
    if not acquisition_free.empty:
        shown_start = acquisition_free.iloc[0]
        shown_period = f"{selected:%B %Y}" if shown_start == selected else (
            f"{shown_start:%B %Y} – {selected:%B %Y}"
        )
        st.info(f"The synthetic generator stops acquisition in its final three months, "
                f"so no new customers join in {shown_period}. Cancellations reduce recurring "
                "revenue during that period.")
    left, right = st.container(key="responsive_revenue").columns(2)
    with left:
        series = st.radio("Recurring revenue", ["MRR", "ARR run rate"], horizontal=True)
        field = {"MRR": "mrr", "ARR run rate": "arr"}[series]
        chart(line(metrics, "month", field, markers=True).update_yaxes(title=f"{series} (£)"),
              pounds_axis=True)
        exact_values("Recurring revenue trend values", pd.DataFrame({
            "Month": metrics.month.dt.strftime("%B %Y"), f"{series} (£)": metrics[field].map(pounds)
        }))
    with right:
        st.markdown("**MRR bridge**")
        st.caption("Opening is the prior month’s closing balance. Closing includes this "
                   "month’s new and cancelled recurring revenue.")
        stages = ["Opening", "New", "Cancelled", "Closing"]
        amounts = [pounds(current.opening_mrr), signed_pounds(current.new_mrr),
                   signed_pounds(-current.lost_mrr), pounds(current.mrr)]
        chart(go.Figure(go.Waterfall(
            x=stages,
            y=[current.opening_mrr, current.new_mrr, -current.lost_mrr, 0],
            measure=["absolute", "relative", "relative", "total"], textposition="outside",
            showlegend=False,
            text=amounts, hovertemplate="%{x}: %{text}<extra></extra>",
            increasing={"marker": {"color": TEAL}}, decreasing={"marker": {"color": RUST}},
            totals={"marker": {"color": "#456379"}},
        )).update_yaxes(title="MRR (£)"), pounds_axis=True)
        exact_values("MRR bridge values", pd.DataFrame({"Stage": stages, "MRR": amounts}))
    left, right = st.container(key="responsive_movements").columns(2)
    with left:
        st.markdown("**Customer movements**")
        movements = metrics.rename(columns={"new_customers": "New", "cancellations": "Cancelled"})
        fig = line(movements, "month", ["New", "Cancelled"], markers=True,
                   line_dash="variable", symbol="variable")
        fig.update_traces(line_color=NEW_CUSTOMERS, selector={"name": "New"})
        fig.update_traces(line_color=CANCELLATIONS, selector={"name": "Cancelled"})
        chart(fig.update_yaxes(title="Organisations"))
        exact_values("Customer movement values", movements[["month", "New", "Cancelled"]]
                     .assign(month=metrics.month.dt.strftime("%B %Y")).rename(columns=LABELS))
    with right:
        st.markdown("**Closing MRR by plan**")
        closing = data.silver.loc[data.silver.month.eq(selected) & ~data.silver.cancelled]
        plans = closing.groupby("plan", as_index=False).contracted_mrr.sum()
        chart(px.bar(plans, x="plan", y="contracted_mrr", color="plan", labels=LABELS,
                     color_discrete_map=PLAN_COLORS).update_layout(showlegend=False),
              pounds_axis=True)
        exact_values("Closing MRR by plan values", plans.assign(
            contracted_mrr=plans.contracted_mrr.map(pounds)).rename(columns=LABELS))
    st.markdown("**Monthly churn trends**")
    trends = metrics.rename(columns={
        "customer_churn_rate": "Customer churn", "revenue_churn": "Revenue churn"
    })
    st.caption("Customer churn divides cancellations by opening organisations plus new joins. "
               "Revenue churn divides cancelled opening-base MRR by total opening MRR.")
    fig = line(trends, "month", ["Customer churn", "Revenue churn"], markers=True,
               line_dash="variable", symbol="variable")
    fig.update_traces(line_color=CANCELLATIONS, selector={"name": "Customer churn"})
    fig.update_traces(line_color=REVENUE_CHURN, selector={"name": "Revenue churn"})
    fig.update_traces(hovertemplate="%{x|%B %Y}: %{y:.2%}")
    chart(fig.update_yaxes(title="Monthly rate"), percent_axis="y")
    churn_values = trends[["Customer churn", "Revenue churn"]].map(
        lambda value: "Undefined" if pd.isna(value) else f"{value:.2%}"
    )
    churn_values.insert(0, "Month", metrics.month.dt.strftime("%B %Y"))
    exact_values("Monthly churn values", churn_values)
    with st.expander("Metric definitions"):
        st.markdown(
            "Closing MRR sums active recurring contracts. ARR is 12 times closing MRR. "
            "Customer churn uses opening organisations plus new joins. Customer and revenue "
            "retention track only the opening base. Revenue churn is the share of opening "
            "MRR cancelled, and gross revenue retention is its complement. Rates with an "
               "empty denominator are undefined and show a dash in the cards. "
               "Plans and prices remain fixed for each "
            "organisation in the simulator."
        )


def reset_customer_filters() -> None:
    # Replace the widgets so cleared client-side controls receive fresh defaults.
    st.session_state.customer_filter_revision = st.session_state.get(
        "customer_filter_revision", 0
    ) + 1


SEGMENT_MEASURES = {
    "engagement": ("Share of licensed seats with an active user (0–100%).", ".2%"),
    "features_adopted": ("Number of product features in use (0–12).", ".2f"),
    "satisfaction_score": ("Customer satisfaction score (0–100).", ".2f"),
    "onboarding_completion": ("Share of onboarding completed (0–100%).", ".2%"),
    "support_tickets": ("Support tickets recorded this month (whole-number count).", ".2f"),
    "open_tickets": ("Outstanding support tickets this month (whole-number count).", ".2f"),
    "payment_failed": ("Share of organisations with a failed payment this month (0–100%).", ".2%"),
}


def customers() -> None:
    page_heading("Customer Intelligence", "Segment engagement, product use and customer health.")
    rows = load_business().silver
    all_plans = sorted(rows.plan.unique())
    max_tenure = int(rows.tenure_months.max())
    revision = st.session_state.get("customer_filter_revision", 0)
    date_col, plan_col, tenure_col, reset_col = st.container(key="customer_filters").columns(
        [1.1, 1.65, 1.15, .8], vertical_alignment="bottom"
    )
    with date_col:
        month = month_select(rows.month, key=f"customer_month_{revision}")
    plans = plan_col.multiselect(
        "Subscription plans", all_plans, default=all_plans, key=f"customer_plans_{revision}"
    )
    tenure = tenure_col.slider(
        "Tenure (months)", 1, max_tenure, (1, max_tenure), key=f"customer_tenure_{revision}"
    )
    reset_col.button("Reset filters", on_click=reset_customer_filters)
    st.caption("Month, plans and tenure filter the current snapshot, segment charts and directory. "
               "Cohorts use month and plans. Reset restores the latest month, all plans, full "
               "tenure and a blank search. Workspace filters start fresh when you return.")
    snapshot = active_customers(rows, month, plans, tenure)
    if snapshot.empty:
        st.info("No active organisations match these filters.")
        st.caption("The current CSV export contains 0 records.")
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
                   f"{counted(len(snapshot), 'organisation')}. Engagement is the mean of "
                   "observed organisation-level active users divided by licensed seats.")
        left, right = st.container(key="responsive_customer_charts").columns(2)
        with left:
            st.markdown("**Organisations by plan**")
            plans_count = snapshot.groupby("plan", as_index=False).size()
            chart(px.bar(plans_count, x="plan", y="size", color="plan",
                         labels={"size": "Organisations", "plan": "Plan"},
                         color_discrete_map=PLAN_COLORS))
        with right:
            st.markdown("**Tenure distribution**")
            chart(px.histogram(snapshot, x="tenure_months", nbins=18, labels=LABELS,
                               color_discrete_sequence=PALETTE).update_yaxes(title="Organisations"))
        fields = list(SEGMENT_MEASURES)
        st.subheader("Segment health")
        field = st.selectbox("Segment measure", fields, format_func=LABELS.get)
        definition, value_format = SEGMENT_MEASURES[field]
        groups = snapshot.groupby("plan")[field].agg(["mean", "count", "size"]).reset_index()
        observed = int(groups["count"].sum())
        missing = counted(len(snapshot) - observed, "missing measurement")
        st.caption(f"{definition} Observed for {observed:,} of "
                   f"{counted(len(snapshot), 'eligible organisation')}. "
                   f"Means use observed values ({missing} excluded).")
        chart(px.bar(groups, x="plan", y="mean", color="plan", hover_data=["count", "size"],
                     labels={"mean": f"Mean {LABELS[field].lower()}", "plan": "Plan",
                             "count": "Observed organisations", "size": "Eligible organisations"},
                     color_discrete_map=PLAN_COLORS),
              percent_axis="y" if value_format.endswith("%") else "")
        exact_values("Segment values and coverage", pd.DataFrame({
            "Plan": groups.plan,
            f"Mean {LABELS[field].lower()}": groups["mean"].map(
                lambda value: f"{value:{value_format}}" if pd.notna(value) else "Unknown"
            ),
            "Observed": groups["count"], "Eligible": groups["size"],
            "Missing": groups["size"] - groups["count"],
        }))
        st.subheader("Customer directory")
        st.caption("Search narrows the directory, profile choices and CSV export. The selected "
                   "profile shows all recorded history through the reporting month.")
        query = st.text_input("Search organisation ID", key=f"customer_search_{revision}").strip()
        directory = snapshot.loc[
            snapshot.organisation_id.str.contains(query, case=False, regex=False)
        ]
        st.caption(f"The current CSV export contains {counted(len(directory), 'record')}.")
        if directory.empty:
            st.info("No organisations match that search.")
        else:
            fields = ["organisation_id", "plan", "tenure_months", "seats", "active_users",
                      "contracted_mrr", *fields]
            table(directory[fields])
            download(directory[fields], "customers")
            customer = st.selectbox("Customer profile", sorted(directory.organisation_id))
            history = rows.loc[rows.organisation_id.eq(customer) & rows.month.le(month)].copy()
            st.caption(f"Recorded history: {history.month.min():%B %Y} – "
                       f"{history.month.max():%B %Y}.")
            profile_history(history.assign(engagement=history.active_users / history.seats))
    st.subheader("Customer cohort retention")
    st.caption("Each rate divides active organisations at that age by the original joining "
               "population for the selected plans, including same-month cancellations. "
               "Pale cells can show observed 0% retention. Blank cells are future ages "
               "that have not elapsed by the reporting month.")
    cohorts = cohort_retention(rows, month, plans)
    if cohorts.empty:
        st.info("No join cohorts are available for these plans.")
    else:
        chart(px.imshow(
            cohorts, x=cohorts.columns, y=cohorts.index.strftime("%b %Y"),
            aspect="auto", zmin=0, zmax=1,
            labels={"x": "Months since joining (1 = join month)", "y": "Join cohort",
                    "color": "Active"},
            color_continuous_scale=["#EFF6F4", "#0B7169"],
        ).update_coloraxes(colorbar_tickformat=".0%").update_traces(
            hovertemplate="%{y}, month %{x}<br>Active: %{z:.2%}<extra></extra>"), height=460)
        with st.expander("Cohort retention values"):
            cohort = month_select(cohorts.index, "Join cohort")
            population = rows.loc[rows.plan.isin(plans) & rows.month.eq(cohort)
                                  & rows.tenure_months.eq(1)]
            st.caption(f"Original joining population: {counted(len(population), 'organisation')}.")
            st.table(pd.DataFrame({
                "Months since joining (1 = join month)": cohorts.columns,
                "Retention": cohorts.loc[cohort].map(
                    lambda value: f"{value:.2%}" if pd.notna(value) else "Not yet elapsed"
                ).to_numpy(),
            }), hide_index=True)


def churn() -> None:
    page_heading("Churn & Retention Intelligence",
                 "Prioritise monthly outreach using calibrated three-month churn probabilities.")
    ledger = load_business().silver
    scores = load_risk_scores()
    historical = scores.month.le(ledger.month.max() - pd.DateOffset(months=HORIZON))
    with st.container(horizontal=True, vertical_alignment="bottom"):
        mode = st.radio("View", ["Recent snapshots", "Historical evaluation"], horizontal=True)
        is_historical = mode == "Historical evaluation"
        eligible = scores.loc[historical if is_historical else ~historical]
        month = month_select(eligible.month, "Prediction snapshot", key=f"risk_{is_historical}")
        capacity = st.slider("Monthly outreach capacity (%)", 0, 100, 20, step=1)
    if eligible.empty or month is None:
        st.info("No prediction months are available in this view.")
        return
    ranked = prioritise(eligible.loc[eligible.month.eq(month)], capacity)
    start = month_end(month, 1).replace(day=1)
    end = month_end(month, HORIZON)
    availability = "available" if is_historical else "unavailable"
    st.caption(f"Snapshot: {date_label(month_end(month))}. Three-month outcome window: "
               f"{date_label(start)} to {date_label(end)}. "
               f"Complete observed outcomes are {availability}.")
    if is_historical:
        ranked["observed_churn"] = observed_outcomes(ledger, ranked)
        st.caption("Held-out historical scores on the Forma demo population. Observed outcomes "
                   "are joined after scoring. Fixed benchmark results are in Model Performance.")
    selected = ranked.loc[ranked.prioritised]
    for col, (label, value) in zip(st.columns(4), [
        ("Eligible accounts", count(len(ranked))),
        ("Outreach slots", count(len(selected))),
        ("Prioritised contracted MRR", pounds(selected.contracted_mrr.sum())),
        ("Probability-weighted MRR", pounds(selected.weighted_mrr.sum())),
    ]):
        col.metric(label, value)
    st.caption("Eligible accounts are active accounts scored at snapshot close. "
               "Outreach slots are the whole-account quota. Prioritised contracted MRR is the "
               "sum of those accounts’ monthly contracts. Probability-weighted MRR exposure "
               "sums each selected account’s predicted probability × contracted MRR.")
    st.caption("Predictions estimate future churn. Historical evaluation uses cancellations "
               "observed after scoring. Actual losses and the causal effect of outreach "
               "remain unverified.")
    if is_historical:
        events = int(ranked.observed_churn.sum())
        captured = int(selected.observed_churn.sum())
        precision = captured / len(selected) if len(selected) else np.nan
        recall = captured / events if events else np.nan
        st.caption(f"Observed churn {counted(events, 'account')} · "
                   f"Outreach precision {percent(precision)} · "
                   f"Outreach recall {percent(recall)}")
        st.caption("Historical precision is the share of prioritised accounts that churned. "
                   "Historical recall is the share of eventual churners that were prioritised.")
    left, right = st.container(key="responsive_risk_distribution").columns([3, 2])
    with left:
        st.markdown("**Risk distribution**")
        distribution = risk_distribution(ranked)
        chart(px.bar(
            distribution, x="Predicted risk", y=["Prioritised", "Other eligible"],
            pattern_shape="variable", labels={"Predicted risk": "Predicted churn probability",
                                              "value": "Accounts", "variable": "Group"},
            color_discrete_sequence=[TEAL, "#697D82"], barmode="stack",
        ))
        st.caption("Bands include their lower bound. The last band includes 100%.")
        exact_values("Risk distribution counts", distribution)
    with right:
        st.markdown("**Monthly allocation**")
        st.progress(len(selected) / len(ranked) if len(ranked) else 0.0,
                    text=f"{len(selected):,} of {counted(len(ranked), 'eligible account')} prioritised")
        st.caption(f"The quota is {capacity}% of eligible accounts, rounded down to whole "
                   f"accounts ({counted(len(selected), 'outreach slot')}). The highest "
                   "scores fill those slots. Exact ties are ranked by organisation ID, "
                   "in ascending order. Directory search leaves this allocation intact.")
        if selected.empty:
            st.caption("The current quota yields no prioritised accounts.")
        else:
            lowest = selected.probability.min()
            st.markdown(f"**Lowest prioritised score** {lowest:.2%}")
            st.caption("This score reflects the ranking and quota for this snapshot.")
            tied = ranked.probability.eq(lowest)
            tied_selected = (tied & ranked.prioritised).sum()
            if tied_selected < tied.sum():
                st.caption(f"At that score, the quota selected {tied_selected:,} of "
                           f"{counted(tied.sum(), 'tied account')} in organisation ID order.")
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
        st.info("No accounts match the directory selection. Choose All eligible to see "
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
    history = ledger.loc[ledger.organisation_id.eq(customer) & ledger.month.le(month)]
    risk_facts(feature.iloc[0], history.sort_values("month"), contribution)
    with st.expander("Technical explanation and all transformed feature contributions"):
        chart(px.bar(
            x=drivers.values, y=[feature_name(name) for name in drivers.index], orientation="h",
            color=np.where(drivers.gt(0), "Raises risk", "Lowers risk"),
            color_discrete_map={"Raises risk": RUST, "Lowers risk": TEAL},
            labels={"x": "Contribution to raw log odds", "y": "", "color": ""},
        ), height=335)
        st.caption(f"Raw model log odds {baseline + contribution.sum():+.6f} · Training "
                   f"background {baseline:+.6f}. All terms sum with the background to "
                   "reconstruct the raw score. A sigmoid fitted on later development data "
                   "produces the displayed probability.")
        st.table(contribution.rename("Raw log-odds contribution").rename(index=feature_name)
                 .rename_axis("Feature").reset_index().round(8), hide_index=True)
    profile_history(history.assign(engagement=history.active_users / history.seats))


def risk_distribution(ranked: pd.DataFrame) -> pd.DataFrame:
    """Use the same explicit risk bands for the plot and its numerical alternative."""
    bands = pd.cut(ranked.probability, [*(step / 10 for step in range(10)), np.inf],
                   labels=PROBABILITY_BANDS, right=False)
    return pd.crosstab(bands, ranked.prioritised).reindex(
        index=PROBABILITY_BANDS, columns=[True, False], fill_value=0
    ).rename(columns={True: "Prioritised", False: "Other eligible"}).rename_axis(
        index="Predicted risk", columns=None
    ).reset_index()


def risk_facts(feature: pd.Series, history: pd.DataFrame, terms: pd.Series) -> None:
    """Pair model directions with the observations available at this snapshot."""
    change = (history.active_users / history.seats).diff().iloc[-1]
    facts = [
        ("Satisfaction", "satisfaction_score", feature.satisfaction_score, "{:.1f} / 100"),
        ("Engagement", "engagement", feature.engagement, "{:.1%} of licensed seats used"),
        ("Product adoption", "features_adopted", feature.features_adopted, "{:.0f} / 12 features"),
        ("Engagement change", "engagement_change", change, ""),
        ("Open support tickets", "open_tickets", feature.open_tickets, "ticket"),
        ("Tenure", "tenure_months", feature.tenure_months, "month"),
    ]
    st.caption("These account measurements were available at the snapshot. Directions show "
               "learned associations relative to the model’s training background. "
               "They do not establish causes for cancellation.")
    for label, field, value, fmt in facts:
        term = terms.get(f"numeric__{field}", 0)
        if pd.isna(value):
            fact = "Unknown (comparison needs two observations)" if field == (
                "engagement_change"
            ) else "Unknown (measurement missing)"
            missing_term = terms.get(f"numeric__missingindicator_{field}", 0)
            direction = "raises" if missing_term > 0 else "lowers"
            detail = f" · Missingness indicator {direction} the raw risk score." if (
                missing_term
            ) else ""
        else:
            if field in {"open_tickets", "tenure_months"}:
                fact = counted(value, fmt)
            elif field == "engagement_change":
                fact = f"{percentage_points(value)} since last month"
            else:
                fact = fmt.format(value)
            direction = "Risk-raising" if term > 0 else "Risk-lowering"
            detail = f" · {direction} association" if term else ""
        st.markdown(f"**{label}** · {fact}{detail}")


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
            line_dash="variable", symbol="variable",
        ).update_xaxes(title="Months from landmark", dtick=1).update_yaxes(
            title="Survival probability"), percent_axis="y", height=330)
        landmarks = counted(horizons.rows.iloc[0], "held-out development landmark")
        st.caption("The research model increasingly underestimated survival beyond three months. "
                   f"Every horizon uses the same {landmarks} with six "
                   "months of administrative follow-up. The chart narrows the probability "
                   "axis to show this aggregate gap.")
        table(evaluated.rename(columns={
            "horizon": "Months", "rows": "Landmarks", "roc_auc": "ROC-AUC",
            "average_precision": "Average precision", "brier": "Brier", "prevalence": "Churn rate",
        }), height=252)
    with snapshot:
        anchor = month_end(load_business().silver.month.max())
        st.caption(f"Forecast anchor: {date_label(anchor)}. These account-level estimates are "
                   "conditional on an active subscription at that month end. Held-out "
                   "evaluation summarises a separate historical population.")
        plans = st.multiselect("Forecast plans", sorted(latest.plan.unique()),
                              default=sorted(latest.plan.unique()))
        view = latest.loc[latest.plan.isin(plans)]
        if view.empty:
            st.info("Select a subscription plan to see forecasts.")
        else:
            horizon_columns = list(range(1, MAX_HORIZON + 1))
            means = view.groupby("plan")[horizon_columns].mean().T.rename_axis("Horizon")
            st.markdown("**Mean forecast by plan**")
            counts = view.plan.value_counts().to_dict()
            means = means.rename(columns=lambda name: f"{name.title()} ({counts[name]:,})")
            chart(line(means.reset_index(), "Horizon", means.columns, markers=True,
                       line_dash="variable", symbol="variable")
                  .update_xaxes(title="Months from landmark", dtick=1)
                  .update_yaxes(range=[0, 1.02], title="Mean survival"), percent_axis="y")
            customer = st.selectbox("Forecast customer", sorted(view.organisation_id))
            curve = view.set_index("organisation_id").loc[customer, horizon_columns]
            st.markdown(f"**{customer} survival forecast**")
            series = curve.rename_axis("Horizon").rename("Survival probability").reset_index()
            series["Through month end"] = [month_end(anchor, step) for step in horizon_columns]
            chart(line(series, "Through month end", "Survival probability", markers=True)
                  .update_xaxes(title="Through month end", tickmode="array",
                                tickvals=series["Through month end"], tickformat="%b %Y",
                                hoverformat="%-d %B %Y")
                  .update_yaxes(range=[0, 1.02]), percent_axis="y")
            st.metric("Six-month predicted retention", percent(curve.iloc[-1], 4))
            st.caption(f"The model estimates a {curve.iloc[-1]:.1%} chance that {customer} "
                       f"remains subscribed through {date_label(month_end(anchor, MAX_HORIZON))}. "
                       "This is an estimated chance over a fixed period. The individual "
                       "outcome remains uncertain.")
            exact_values("One-to-six-month forecast values", series.assign(**{
                "Through month end": series["Through month end"].map(date_label),
                "Survival probability": series["Survival probability"].map(
                    lambda value: percent(value, 4)
                ),
            }))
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
    logistic_ap = summary.set_index("Model").loc["Logistic regression", "Average precision"]
    st.caption(f"Logistic regression mean independent AP in this cohort: {logistic_ap:.4f}.")
    overview, calibration, stability = st.tabs(["Comparison", "Calibration", "Population stability"])
    with overview:
        fig = px.bar(
            summary, x="Average precision", y="Model", orientation="h",
            error_x=summary["AP CI high"] - summary["Average precision"],
            error_x_minus=summary["Average precision"] - summary["AP CI low"],
        ).update_traces(marker_color=np.where(
            summary.Model.eq("Logistic regression"), TEAL, "#829599"
        )).update_yaxes(autorange="reversed")
        chart(fig.update_xaxes(tickformat=".2f", hoverformat=".4f"),
              height=max(295, 35 * len(summary)))
        st.caption("Horizontal intervals are 95% organisation-bootstrap intervals, conditional "
                   "on the fixed populations and fits. Values are unweighted means across seeds.")
        st.markdown("**Discrimination and outreach**")
        table(summary[[
            "Model", "Development AP", "Average precision", "ROC-AUC", "Precision @ 20%",
            "Recall @ 20%", "Lift @ 20%", "Paired CI low", "Paired CI high",
        ]], height=max(150, 36 * len(summary) + 36))
        st.caption("Paired bounds are the AP difference versus logistic regression. Outreach "
                   "uses raw scores and a fixed, rounded-down monthly quota per population.")
        with st.expander("How to read ranking, outreach and uncertainty"):
            st.markdown(
                "- **Average precision (AP)** summarises precision across recall levels. "
                "Higher is better. The event prevalence is the no-skill baseline.\n"
                "- **ROC-AUC** measures how often a churner scores above a non-churner, "
                "with half credit for ties.\n"
                "- **Precision** is the share of prioritised accounts that churned. "
                "**Recall** is the share of eventual churners that were prioritised. "
                "**Outreach lift** divides precision by the underlying churn rate.\n"
                "- **Bootstrap intervals** resample organisations with the fitted models "
                "held fixed. Marginal intervals describe each model’s AP. Paired intervals "
                "use the same resamples to estimate the AP difference versus logistic "
                "regression."
            )
        st.markdown("**Computational efficiency**")
        table(summary[["Model", "Fit (ms)", "Inference (ms)"]],
              height=max(150, 36 * len(summary) + 36))
        st.caption(f"CPU execution timings cover fitting and scoring, including preprocessing. "
                   f"Inference is averaged across populations. Peak resident memory (RSS) "
                   f"was {result['process_peak_rss_mib']:,.0f} MiB for the whole process.")
    with calibration:
        label = st.selectbox("Reliability model", summary.Model, key=f"reliability_{result['mode']}")
        key = next(key for key in result["candidates"] if MODEL_NAMES.get(key, key) == label)
        pooled = reliability(result, key)
        pooled = pooled.assign(Band=pooled.bin.map(dict(enumerate(PROBABILITY_BANDS))))
        peak = pooled[["mean_probability", "event_rate"]].max().max()
        extent = min(1.0, max(.10, np.ceil((peak + .01) * 20) / 20)) if pd.notna(peak) else .10
        fig = px.line(
            pooled, "mean_probability", "event_rate", color="Stage", line_dash="Stage",
            symbol="Stage", markers=True, category_orders={"Stage": ["Raw", "Calibrated"]},
            line_dash_map={"Raw": "solid", "Calibrated": "dash"},
            color_discrete_map={"Raw": SLATE, "Calibrated": TEAL}, custom_data=["Band", "rows"],
        )
        fig.update_traces(hovertemplate="Band: %{customdata[0]}<br>Mean probability: %{x:.2%}"
                          "<br>Observed churn: %{y:.2%}<br>Observations: %{customdata[1]:,}")
        fig.add_scatter(x=[0, extent], y=[0, extent], mode="lines", name="Perfect calibration",
                        line={"dash": "dot", "color": "#526468"}, hoverinfo="skip")
        fig.update_xaxes(title="Mean predicted probability", range=[0, extent], constrain="domain")
        fig.update_yaxes(title="Observed churn rate", range=[0, extent], constrain="domain",
                         scaleanchor="x", scaleratio=1)
        chart(fig, percent_axis="xy", height=365)
        st.caption("Each point pools a probability band across populations. "
                   "Bands with fewer than 50 observations are omitted. "
                   "Points closer to the diagonal show better agreement.")
        if pooled.empty:
            st.info("No probability band has at least 50 observations for this model.")
        else:
            values = pooled.assign(**{
                "Mean predicted probability": pooled.mean_probability.map("{:.2%}".format),
                "Observed churn rate": pooled.event_rate.map("{:.2%}".format),
                "Observations": pooled.rows,
            })
            exact_values("Calibration bin values", values[[
                "Stage", "Band", "Observations", "Mean predicted probability", "Observed churn rate"
            ]])
        st.caption("Brier score measures mean squared probability error. Lower is better.")
        table(summary[["Model", "Raw Brier", "Calibrated Brier", "Calibrated log loss"]],
              height=max(150, 36 * len(summary) + 36))
    with stability:
        chosen = st.multiselect(
            "Models to compare", summary.Model, default=summary.Model.iloc[:3].tolist(),
            key=f"stability_{result['mode']}",
        )
        if not chosen:
            st.info("Select a model to view its results across populations.")
        else:
            rows = per_seed.loc[per_seed.Model.isin(chosen)]
            chart(line(rows, "Population", "Average precision", color="Model", markers=True,
                       line_dash="Model", symbol="Model")
                  .update_yaxes(tickformat=".2f", hoverformat=".4f"), height=335)
            table(rows)


def research() -> None:
    page_heading("Model Performance & Research",
                 "Frozen experiments, independent validation and model diagnostics.")
    cohort = st.radio("Benchmark cohort", ["Full cohort", "Matched foundation cohort"],
                      horizontal=True)
    name = "full_benchmark" if cohort == "Full cohort" else "foundation_benchmark"
    if cohort == "Matched foundation cohort":
        st.info("Logistic regression, TabPFN v2 and TabICL v2 share the same smaller "
                "label-blind samples (512 test rows per population, 768 training rows) "
                "and logistic regression is the comparator. CatBoost was evaluated in "
                "the full-cohort benchmark only.")
    else:
        st.info("CatBoost was selected prospectively under the frozen development protocol. "
                "Logistic regression achieved the highest mean independent average precision, "
                "led four of the five independent populations and serves as the dashboard "
                "reference and comparator.")
    benchmark_panel(saved_result(name))
    st.subheader("Findings and limitations")
    diagnostics = saved_result("extended_diagnostics")
    conformal = diagnostics["conformal"]
    st.markdown(
        f"Conformal prediction reached **{conformal['coverage']:.2%} marginal coverage** and "
        f"**{conformal['by_class']['1']['coverage']:.0%} churn-class coverage**. "
        "Neither tested foundation model exceeded logistic regression on the matched samples. "
        "TabM results apply to the two tested 20-epoch configurations. "
        "TabPFN 3.5 was excluded under its weight licence. "
        "Real-world calibration, performance and retention intervention effects remain "
        "unverified."
    )
    st.subheader("Explainability")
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
        ("Raw records", report["input_rows"]), ("Validated records", report["output_rows"]),
        ("Duplicates removed", report["duplicates_removed"]),
        ("Quarantined records", report["quarantined_rows"]),
    ]):
        col.metric(label, count(value))
    st.markdown(
        f"**{counted(report['input_rows'], 'raw record')} = "
        f"{counted(report['output_rows'], 'validated record')} + "
        f"{counted(report['duplicates_removed'], 'removed duplicate')} + "
        f"{counted(report['quarantined_rows'], 'quarantined record')}.**"
    )
    st.caption(f"Cleaning set {counted(report['invalid_tickets'], 'invalid support value')} "
               "to missing and kept the affected records in the ledger.")
    left, right = st.container(key="responsive_quality").columns([2, 3])
    with left:
        st.markdown("**Validation checks**")
        table(pd.DataFrame([
            ("Invalid usage values set to missing", report["invalid_usage"]),
            ("Invalid support values set to missing", report["invalid_tickets"]),
            ("Unknown usage after cleaning", report["missing_usage"]),
            ("Unknown support after cleaning", report["missing_tickets"]),
        ], columns=["Check", "Records"]), height=182)
    with right:
        st.markdown("**Missing measurements**")
        st.caption(f"Raw counts use {counted(report['input_rows'], 'source row')}. "
                   f"Validated counts use {counted(report['output_rows'], 'row')}.")
        completeness = data.completeness
        affected = completeness.loc[completeness[["Raw missing", "Clean missing"]].sum(axis=1).gt(0)]
        long = affected.melt("Field", value_vars=["Raw missing", "Clean missing"],
                             var_name="Layer", value_name="Measurements")
        chart(px.bar(long, x="Field", y="Measurements", color="Layer", pattern_shape="Layer",
                     barmode="group", color_discrete_sequence=PALETTE), height=238)
    with st.expander("Field completeness"):
        st.caption(f"Validated completeness divides observed values for each field by all "
                   f"{counted(report['output_rows'], 'validated row')}.")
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
        "**Measurements.** Zero active users or tickets are observed values. Missing usage "
        "reduces the accounts represented in engagement averages. Unknown ticket counts or "
        "satisfaction make support and account health harder to assess. Dashboard aggregates "
        "use available observations. Numeric model pipelines impute "
        "training medians and include fitted missing indicators. The frozen engagement-change "
        "feature fills unknown change with zero and includes recent observation-count features.\n\n"
        "**Time boundaries.** At each month end, the model uses measurements available "
        "through that date. The churn outcome window starts the following day and spans "
        "three calendar months. Preprocessing is fitted on training data only. Calibration "
        "uses later development snapshots separated by a time gap. Serving attaches outcomes "
        "after scoring and requires complete follow-up for historical churn evaluation. "
        "Survival uses follow-up through cancellation or the end of observation.\n\n"
        "**Evaluation.** Forma views are seeded independently from model training and from the "
        "five fixed research populations. Frozen research results stay fixed when dashboard "
        "filters change. Synthetic behaviours, fixed contracts and simulated missingness "
        "constrain what generalises to real businesses."
    )
