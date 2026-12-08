"""Tune on development history, calibrate separately, evaluate on fresh populations."""
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from cri.enhanced_simulation import simulate_enhanced
from cri.feature_study import EXTRA, expanded_features
from cri.modelling import FEATURES, make_pipeline
from cri.quality import clean, corrupt
from cri.scenario_study import OBSERVED
from cri.simulation import SimulationConfig


def cleaned_population(seed: int) -> pd.DataFrame:
    silver, rejected, _ = clean(corrupt(simulate_enhanced(SimulationConfig(seed=seed))))
    if not rejected.empty:
        raise ValueError("Unresolved conflicts")
    return silver


def population(seed: int) -> pd.DataFrame:
    return expanded_features(cleaned_population(seed))


def fit_model(train, extra, strength):
    model = make_pipeline(LogisticRegression(max_iter=1000, C=strength))
    columns = model.named_steps["preprocessing"].transformers
    columns[0] = (columns[0][0], columns[0][1], columns[0][2] + extra)
    features = FEATURES + extra
    model.fit(train[features], train.churn)
    return model, features


def metrics(y, scores):
    return {
        "roc_auc": float(roc_auc_score(y, scores)),
        "average_precision": float(average_precision_score(y, scores)),
        "brier": float(brier_score_loss(y, scores)),
        "prevalence": float(y.mean()),
    }


def study():
    dev = population(73)
    months = sorted(dev.month.unique())
    deadline = dev.month + pd.DateOffset(months=3)
    candidates = []
    for name, extra in [("original", []), ("historical", EXTRA), ("enhanced", EXTRA + OBSERVED)]:
        for strength in [.001, .01, .1, 1.0]:
            scores = []
            for index in [12, 18]:
                start = pd.Timestamp(months[index])
                end = pd.Timestamp(months[index + 3])
                train = dev.loc[deadline < start]
                valid = dev.loc[(dev.month >= start) & (dev.month <= end)]
                model, features = fit_model(train, extra, strength)
                prediction = model.predict_proba(valid[features])[:, 1]
                scores.append(average_precision_score(valid.churn, prediction))
            candidates.append((float(np.mean(scores)), name, strength, extra))
    best = max(candidates, key=lambda item: item[0])
    # Final fit and calibration use separate chronological windows.
    calibration_start = pd.Timestamp(months[25])
    train = dev.loc[deadline < calibration_start]
    calibration = dev.loc[dev.month >= calibration_start]
    model, features = fit_model(train, best[3], best[2])
    calibrator = LogisticRegression(C=1000, max_iter=1000)
    calibrator.fit(model.decision_function(calibration[features]).reshape(-1, 1),
                   calibration.churn)
    results = []
    # These seeds are fixed before evaluation; no model selection uses them.
    for seed in [101, 202, 303]:
        frame = population(seed)
        test = frame.loc[frame.month >= calibration_start]
        raw = model.predict_proba(test[features])[:, 1]
        calibrated = calibrator.predict_proba(
            model.decision_function(test[features]).reshape(-1, 1)
        )[:, 1]
        baseline = np.full(len(test), train.churn.mean())
        ranked = test.assign(score=calibrated).sort_values(
            ["month", "score", "organisation_id"], ascending=[True, False, True]
        )
        parts = [group.head(int(len(group) * .2)) for _, group in ranked.groupby("month")]
        selected = pd.concat(parts)
        results.append({
            "seed": seed, "rows": len(test), "raw": metrics(test.churn, raw),
            "calibrated": metrics(test.churn, calibrated),
            "dummy_brier": float(brier_score_loss(test.churn, baseline)),
            "precision_at_20pct": float(selected.churn.mean()),
            "recall_at_20pct": float(selected.churn.sum() / test.churn.sum()),
        })
    return {
        "selection": {"features": best[1], "C": best[2], "mean_cv_ap": best[0]},
        "candidates": [{"ap": x[0], "features": x[1], "C": x[2]} for x in candidates],
        "independent_tests": results,
    }


if __name__ == "__main__":
    print(json.dumps(study(), indent=2))
