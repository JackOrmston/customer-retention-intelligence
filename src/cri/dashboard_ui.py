"""Forma's shared presentation components and accessible chart conventions."""

import pandas as pd
import plotly.express as px
import streamlit as st

TEAL = "#0B7169"
SLATE = "#456379"
RUST = "#A64735"
INK = "#183335"
PALETTE = [TEAL, SLATE, RUST, "#726190", "#7E6530"]
PLAN_COLORS = {"starter": TEAL, "growth": SLATE, "enterprise": "#726190"}
LABELS = {
    "contracted_mrr": "Contracted MRR (£)",
    "month": "Month",
    "plan": "Plan",
    "engagement": "Engagement",
    "satisfaction_score": "Satisfaction (0–100)",
    "features_adopted": "Features adopted (of 12)",
    "support_tickets": "Support tickets",
    "open_tickets": "Open tickets",
    "active_users": "Active users",
    "seats": "Licensed seats",
    "organisation_id": "Organisation",
    "probability": "Predicted risk",
    "tenure_months": "Tenure (months)",
    "onboarding_completion": "Onboarding completion",
    "payment_failed": "Payment failure",
    "weighted_mrr": "Probability-weighted MRR (£)",
    "observed_churn": "Observed 3-month churn",
    "rank": "Rank",
    "prioritised": "Prioritised",
}


def pounds(value) -> str:
    return "—" if pd.isna(value) else f"£{value:,.0f}"


def signed_pounds(value) -> str:
    sign = "−" if value < 0 else "+" if value > 0 else ""
    return f"{sign}{pounds(abs(value))}"


def month_end(month, offset=0) -> pd.Timestamp:
    return (pd.Timestamp(month).to_period("M") + offset).end_time.normalize()


def exact_values(label: str, rows: pd.DataFrame) -> None:
    with st.expander(label):
        st.table(rows)


def percent(value) -> str:
    return "—" if pd.isna(value) else f"{value:.1%}"


def count(value) -> str:
    return "—" if pd.isna(value) else f"{value:,.0f}"


def page_heading(title: str, description: str) -> None:
    st.title(title)
    st.caption(description)


def month_select(months, label: str = "Reporting month", key=None):
    return st.selectbox(
        label, sorted(pd.Series(months).dropna().unique(), reverse=True),
        format_func=lambda value: pd.Timestamp(value).strftime("%B %Y"), key=key
    )


def chart(figure, *, percent_axis: str = "", height: int = 295) -> None:
    figure.update_layout(
        template="plotly_white", height=height, autosize=True,
        margin={"l": 12, "r": 16, "t": 15, "b": 16}, font={"color": INK, "family": "system-ui"},
        legend={"orientation": "h", "y": 1.02, "yanchor": "bottom", "title_text": ""},
        hoverlabel={"bgcolor": "#FFFFFF", "font_color": INK},
        xaxis={"gridcolor": "#E4EBEA", "automargin": True, "zeroline": False},
        yaxis={"gridcolor": "#E4EBEA", "automargin": True, "zeroline": False},
    )
    if "x" in percent_axis:
        figure.update_xaxes(tickformat=".0%")
    if "y" in percent_axis:
        figure.update_yaxes(tickformat=".0%")
    st.plotly_chart(figure, theme=None, config={"displayModeBar": False}, width="stretch")


def line(rows, x, y, **kwargs):
    return px.line(rows, x=x, y=y, labels=LABELS, color_discrete_sequence=PALETTE, **kwargs)


def table(rows, key: str | None = None, *, height: int = 315) -> None:
    columns = {column: label for column, label in LABELS.items() if column in rows}
    for field, fmt in {
        "probability": "percent", "engagement": "percent", "onboarding_completion": "percent",
        "contracted_mrr": "£%d", "weighted_mrr": "£%.2f",
    }.items():
        if field in rows:
            columns[field] = st.column_config.NumberColumn(LABELS[field], format=fmt)
    st.dataframe(rows, hide_index=True, width="stretch", column_config=columns, height=height,
                 key=key)


def download(rows, name: str) -> None:
    st.download_button(
        "Download filtered CSV", rows.rename(columns=LABELS).to_csv(index=False),
        file_name=f"forma-{name}.csv", mime="text/csv", on_click="ignore",
    )


def profile_history(history: pd.DataFrame) -> None:
    st.subheader("Customer history")
    left, right = st.columns(2)
    for holder, title, fields, axis in [
        (left, "Engagement", "engagement", "y"),
        (right, "Satisfaction", "satisfaction_score", ""),
        (left, "Support activity", ["support_tickets", "open_tickets"], ""),
        (right, "Product adoption", "features_adopted", ""),
        (left, "Recurring revenue", "contracted_mrr", ""),
    ]:
        with holder:
            st.markdown(f"**{title}**")
            fig = line(history, "month", fields, markers=len(history) == 1)
            for trace in fig.data:
                trace.name = LABELS.get(trace.name, trace.name)
            chart(fig, percent_axis=axis, height=245)
