"""Commercial metrics for the simulated subscription ledger."""

import pandas as pd

from cri.analytics import monthly_metrics


def commercial_metrics(rows: pd.DataFrame) -> pd.DataFrame:
    """Reconcile opening to closing balances using signed, observed movements."""
    totals = monthly_metrics(rows)
    movement = rows.assign(
        new_mrr=rows.contracted_mrr.where(rows.tenure_months.eq(1), 0),
        opening_base_losses=rows.contracted_mrr.where(
            rows.cancelled & rows.tenure_months.gt(1), 0
        ),
        opening_base_cancels=(rows.cancelled & rows.tenure_months.gt(1)).astype(int),
    )
    movement = movement.groupby("month", as_index=False)[
        ["new_mrr", "opening_base_losses", "opening_base_cancels"]
    ].sum()
    totals = totals.merge(movement, on="month", validate="one_to_one")
    totals["revenue_churn"] = totals.opening_base_losses / totals.opening_mrr.where(
        totals.opening_mrr.gt(0)
    )
    totals["revenue_retention"] = 1 - totals.revenue_churn
    totals["customer_retention"] = 1 - (
        totals.opening_base_cancels / totals.opening_customers.where(
            totals.opening_customers.gt(0)
        )
    )
    return totals


def active_customers(rows: pd.DataFrame, month, plans, tenure) -> pd.DataFrame:
    """Apply snapshot filters to closing active subscriptions."""
    return rows.loc[
        rows.month.eq(month) & ~rows.cancelled & rows.plan.isin(plans)
        & rows.tenure_months.between(*tenure)
    ].copy()


def cohort_retention(rows: pd.DataFrame, month, plans) -> pd.DataFrame:
    """Divide closed-active counts by original joins, including same-month cancels."""
    history = rows.loc[rows.month.le(month) & rows.plan.isin(plans)].copy()
    joins = history.loc[history.tenure_months.eq(1)].groupby("month").size()
    history["cohort"] = history.organisation_id.map(
        history.loc[history.tenure_months.eq(1)].set_index("organisation_id").month
    )
    counts = history.assign(active=~history.cancelled).groupby(
        ["cohort", "tenure_months"]
    ).active.sum().unstack()
    if counts.empty:
        return counts
    elapsed = (month.year - counts.index.year) * 12 + month.month - counts.index.month + 1
    ages = range(1, int(max(elapsed)) + 1)
    counts = counts.reindex(columns=ages).fillna(0)
    for age in ages:
        counts.loc[elapsed < age, age] = float("nan")
    return counts.div(joins, axis=0)
