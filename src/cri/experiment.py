"""Run a reproducible full-scale benchmark and export held-out risk scores."""
import json
from pathlib import Path

import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import precision_score, recall_score

from cri.modelling import FEATURES, benchmark, temporal_split
from cri.pipeline import run


def experiment(output: Path) -> dict:
    quality = run(output)
    frame = pd.read_parquet(output / "gold/features.parquet")
    report, model = benchmark(frame)
    _, valid, test = temporal_split(frame)
    valid_scores = model.predict_proba(valid[FEATURES])[:, 1]
    # Choose a threshold using validation only, targeting a 20% outreach capacity.
    threshold = float(pd.Series(valid_scores).quantile(.8))
    scores = model.predict_proba(test[FEATURES])[:, 1]
    predicted = scores >= threshold
    report["threshold"] = threshold
    report["test"]["precision"] = float(precision_score(test.churn, predicted, zero_division=0))
    report["test"]["recall"] = float(recall_score(test.churn, predicted, zero_division=0))
    report["test"]["flagged_fraction"] = float(predicted.mean())
    importance = permutation_importance(
        model, test[FEATURES], test.churn, scoring="average_precision",
        n_repeats=3, random_state=42, n_jobs=1,
    )
    report["importance"] = dict(zip(FEATURES, importance.importances_mean.tolist()))
    report["quality"] = quality
    risk = test[["organisation_id", "month", "plan", "contracted_mrr", "churn"]].copy()
    risk["risk_score"] = scores
    risk["flagged"] = predicted
    risk["weighted_mrr_at_risk"] = risk.contracted_mrr * risk.risk_score
    risk.to_parquet(output / "gold/heldout_risk.parquet", index=False)
    (output / "experiment.json").write_text(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    print(json.dumps(experiment(Path("data/synthetic")), indent=2))
