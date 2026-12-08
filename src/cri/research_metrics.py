"""Probability, outreach and organisation-cluster uncertainty metrics."""
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
)

from cri.final_study import metrics


def probability_metrics(frame: pd.DataFrame, scores: np.ndarray) -> dict:
    """Evaluate row-level probabilities and a monthly quota with stable tie-breaking."""
    y = frame.churn
    flagged = scores >= .5
    ranked = frame.assign(score=scores).sort_values(
        ["month", "score", "organisation_id"], ascending=[True, False, True]
    )
    selected = []
    expected_events = 0.
    for _, group in ranked.groupby("month"):
        quota = len(group) // 5
        selected.append(group.head(quota))
        expected_events += quota * group.churn.mean()
    outreach = pd.concat(selected)
    events = int(outreach.churn.sum())
    bins = np.minimum((scores * 10).astype(int), 9)
    reliability = [
        {"bin": i, "rows": int(mask.sum()), "mean_probability": float(scores[mask].mean()),
         "event_rate": float(y.to_numpy()[mask].mean())}
        for i in range(10) if (mask := bins == i).any()
    ]
    return {
        **metrics(y, scores), "log_loss": float(log_loss(y, scores, labels=[0, 1])),
        "precision": float(precision_score(y, flagged, zero_division=0)),
        "recall": float(recall_score(y, flagged, zero_division=0)),
        "f1": float(f1_score(y, flagged, zero_division=0)),
        "outreach_rows": len(outreach), "outreach_events": events,
        "outreach_precision": float(outreach.churn.mean()),
        "outreach_recall": float(events / y.sum()),
        "outreach_lift": float(events / expected_events),
        "outreach_mrr": float(outreach.contracted_mrr.sum()),
        "outreach_churned_mrr": float(outreach.loc[outreach.churn.eq(1), "contracted_mrr"].sum()),
        "reliability": reliability,
    }


def paired_ap_intervals(
    populations: list[tuple[pd.DataFrame, dict[str, np.ndarray]]],
    reference: str = "logistic",
    replicates: int = 300,
) -> dict:
    """Bootstrap organisation clusters within each population, pairing all models."""
    rng = np.random.default_rng(20261208)
    names = list(populations[0][1])
    values = np.empty((replicates, len(populations), len(names)))
    for population_index, (frame, scores) in enumerate(populations):
        cluster, organisations = pd.factorize(frame.organisation_id)
        count = len(organisations)
        labels = frame.churn.to_numpy()
        for index in range(replicates):
            weights = np.bincount(rng.integers(0, count, size=count), minlength=count)[cluster]
            for model_index, name in enumerate(names):
                values[index, population_index, model_index] = average_precision_score(
                    labels, scores[name], sample_weight=weights
                )
    means = values.mean(axis=1)
    baseline = means[:, names.index(reference)]
    return {
        name: {
            "mean_ap_ci95": np.quantile(means[:, i], [.025, .975]).tolist(),
            "difference_vs_logistic_ci95": np.quantile(
                means[:, i] - baseline, [.025, .975]
            ).tolist(),
        }
        for i, name in enumerate(names)
    }
