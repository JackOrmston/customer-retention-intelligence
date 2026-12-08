"""Monthly subscription metrics for the simulated paid customer population."""
import pandas as pd


def monthly_metrics(frame: pd.DataFrame) -> pd.DataFrame:
    data = frame.copy()
    data["lost_mrr"] = data.contracted_mrr.where(data.cancelled, 0)
    data["closing_mrr"] = data.contracted_mrr.where(~data.cancelled, 0)
    data["closing_customer"] = (~data.cancelled).astype(int)
    data["new_customer"] = (data.tenure_months == 1).astype(int)
    result = data.groupby("month", as_index=False).agg(
        customers=("closing_customer", "sum"),
        cancellations=("cancelled", "sum"),
        new_customers=("new_customer", "sum"),
        mrr=("closing_mrr", "sum"),
        lost_mrr=("lost_mrr", "sum"),
        active_users=("active_users", lambda x: x.sum(min_count=1)),
    )
    result["arr"] = 12 * result.mrr
    result["opening_customers"] = result.customers.shift(1, fill_value=0)
    result["opening_mrr"] = result.mrr.shift(1, fill_value=0)
    # Include new arrivals in the exposed population, including same-month cancellations.
    exposed = result.opening_customers + result.new_customers
    result["customer_churn_rate"] = result.cancellations / exposed.where(exposed > 0)
    return result
