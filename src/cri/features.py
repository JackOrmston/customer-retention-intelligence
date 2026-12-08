"""Point-in-time features and future cancellation outcomes."""
import pandas as pd


def monthly_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Compute trailing features through the current completed month."""
    data = frame.sort_values(["organisation_id", "month"]).copy()
    data["engagement"] = data.active_users / data.seats
    groups = data.groupby("organisation_id")
    data["engagement_change"] = groups.engagement.diff().fillna(0)
    data["engagement_mean_3m"] = groups.engagement.transform(
        lambda x: x.rolling(3, min_periods=1).mean()
    )
    data["tickets_3m"] = groups.support_tickets.transform(
        lambda x: x.rolling(3, min_periods=1).sum()
    )
    data["failures_3m"] = groups.payment_failed.transform(
        lambda x: x.rolling(3, min_periods=1).sum()
    )
    return data


def build_features(frame: pd.DataFrame, horizon: int = 3) -> pd.DataFrame:
    if horizon < 1:
        raise ValueError("Horizon must be positive")
    data = monthly_features(frame)
    end = data.month.max()
    events = data.loc[data.cancelled].set_index("organisation_id").month
    event_month = data.organisation_id.map(events)
    deadline = data.month + pd.DateOffset(months=horizon)
    data["churn"] = ((event_month > data.month) & (event_month <= deadline)).astype(int)
    eligible = (~data.cancelled) & (deadline <= end)
    return data.loc[eligible].drop(columns="cancelled").reset_index(drop=True)
