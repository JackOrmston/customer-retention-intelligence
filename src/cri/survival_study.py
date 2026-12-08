"""Landmark discrete-time hazards from administratively censored monthly histories."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from cri.feature_study import EXTRA, trailing_features
from cri.features import monthly_features
from cri.final_study import cleaned_population, fit_model, metrics, population
from cri.modelling import FEATURES, make_pipeline
from cri.scenario_study import OBSERVED

EXTRA_FEATURES = EXTRA + OBSERVED
INPUTS = FEATURES + EXTRA_FEATURES
MAX_HORIZON = 6


def month_gap(later, earlier: pd.Series) -> pd.Series:
    """Calculate whole months between monthly timestamps."""
    return (later.year - earlier.dt.year) * 12 + later.month - earlier.dt.month


def landmarks(raw: pd.DataFrame) -> pd.DataFrame:
    """Attach terminal-event times and administrative follow-up to active landmarks."""
    data = monthly_features(trailing_features(raw))
    events = data.loc[data.cancelled].set_index("organisation_id").month
    data = data.loc[~data.cancelled].copy()
    data["follow_up"] = month_gap(raw.month.max(), data.month)
    event_month = data.organisation_id.map(events)
    time = month_gap(event_month.dt, data.month)
    data["duration"] = time.fillna(data.follow_up).astype(int)
    data["event"] = event_month.notna()
    return data


def person_period(data: pd.DataFrame, cutoff: pd.Timestamp) -> pd.DataFrame:
    """Create observed training risk rows using only outcomes strictly before cutoff."""
    seen = data.loc[data.month < cutoff]
    available = month_gap(cutoff, seen.month) - 1
    parts = []
    for step in range(1, MAX_HORIZON + 1):
        part = seen.loc[(seen.duration >= step) & (available >= step)].copy()
        part["step"] = str(step)
        part["outcome"] = (part.event & (part.duration == step)).astype(int)
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


def fit_hazard(data: pd.DataFrame, cutoff: pd.Timestamp):
    """Fit regularised pooled logistic hazards with a categorical baseline by step."""
    expanded = person_period(data, cutoff)
    model = make_pipeline(LogisticRegression(C=.01, max_iter=1000), EXTRA_FEATURES)
    columns = model.named_steps["preprocessing"].transformers
    name, encoder, _ = columns[1]
    columns[1] = name, encoder, ["plan", "step"]
    return model.fit(expanded[INPUTS + ["step"]], expanded.outcome)


def survival_probabilities(model, frame: pd.DataFrame) -> np.ndarray:
    """Return row-by-horizon survival probabilities from the product of hazards."""
    hazards = np.column_stack([
        model.predict_proba(frame[INPUTS].assign(step=str(step)))[:, 1]
        for step in range(1, MAX_HORIZON + 1)
    ])
    return np.cumprod(1 - hazards, axis=1)


def study() -> dict:
    cutoff = pd.Timestamp("2025-01-01")
    data = landmarks(cleaned_population(73))
    model = fit_hazard(data, cutoff)
    # Keep the same administrative follow-up across all six landmark horizons.
    test = data.loc[data.month.between(cutoff, "2025-06-01") & (data.follow_up >= MAX_HORIZON)]
    survival = survival_probabilities(model, test)
    results = []
    for index, step in enumerate(range(1, MAX_HORIZON + 1)):
        y = (test.event & (test.duration <= step)).astype(int)
        results.append({
            "horizon": step, "rows": len(test), **metrics(y, 1 - survival[:, index]),
            "mean_survival": float(survival[:, index].mean()),
            "observed_survival": float(1 - y.mean()),
        })
    dev = population(73)
    train = dev.loc[dev.month + pd.DateOffset(months=3) < cutoff]
    fixed, features = fit_model(train, EXTRA_FEATURES, .00033616)
    aligned = test[["organisation_id", "month"]].assign(survival_risk=1 - survival[:, 2]).merge(
        dev, on=["organisation_id", "month"], validate="one_to_one"
    )
    if len(aligned) != len(test) or not np.array_equal(
        aligned.churn, (test.event & (test.duration <= 3)).astype(int)
    ):
        raise ValueError("Three-month survival and classification cohorts differ")
    return {
        "seed": 73, "cutoff": str(cutoff.date()), "horizons": results,
        "matched_logistic_3m": metrics(aligned.churn, fixed.predict_proba(aligned[features])[:, 1]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = json.dumps(study(), indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(result)
    else:
        print(result, end="")


if __name__ == "__main__":
    main()
