"""Development-only feature ablation on the unchanged simulator."""
import json

import pandas as pd
from sklearn.linear_model import LogisticRegression

from cri.features import build_features
from cri.modelling import FEATURES, make_pipeline, temporal_split
from cri.quality import clean, corrupt
from cri.simulation import SimulationConfig, simulate


def trailing_features(raw: pd.DataFrame) -> pd.DataFrame:
    """Add observable historical features before defining an outcome."""
    data = raw.sort_values(["organisation_id", "month"]).copy()
    data["usage_ratio"] = data.active_users / data.seats
    groups = data.groupby("organisation_id")
    data["usage_mean_6m"] = groups.usage_ratio.transform(
        lambda x: x.rolling(6, min_periods=2).mean()
    )
    data["usage_std_6m"] = groups.usage_ratio.transform(
        lambda x: x.rolling(6, min_periods=2).std()
    )
    data["usage_delta_3m"] = groups.usage_ratio.diff(3)
    data["usage_observed_3m"] = groups.usage_ratio.transform(
        lambda x: x.rolling(3, min_periods=1).count()
    )
    data["tickets_observed_3m"] = groups.support_tickets.transform(
        lambda x: x.rolling(3, min_periods=1).count()
    )
    return data


def expanded_features(raw: pd.DataFrame) -> pd.DataFrame:
    return build_features(trailing_features(raw))


EXTRA = [
    "usage_mean_6m", "usage_std_6m", "usage_delta_3m",
    "usage_observed_3m", "tickets_observed_3m",
]


def study():
    from sklearn.metrics import average_precision_score, roc_auc_score

    raw, _, _ = clean(corrupt(simulate(SimulationConfig(seed=73))))
    frame = expanded_features(raw)
    train, valid, _ = temporal_split(frame)
    results = {}
    for name, extra in [("baseline", []), ("expanded", EXTRA)]:
        model = make_pipeline(LogisticRegression(max_iter=1000))
        columns = model.named_steps["preprocessing"].transformers
        columns[0] = (columns[0][0], columns[0][1], columns[0][2] + extra)
        features = FEATURES + extra
        model.fit(train[features], train.churn)
        scores = model.predict_proba(valid[features])[:, 1]
        results[name] = {
            "average_precision": float(average_precision_score(valid.churn, scores)),
            "roc_auc": float(roc_auc_score(valid.churn, scores)),
        }
    return results


if __name__ == "__main__":
    print(json.dumps(study(), indent=2))
