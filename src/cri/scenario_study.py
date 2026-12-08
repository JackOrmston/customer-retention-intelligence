"""Compare feature sets within the enhanced development scenario."""
import json

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

from cri.enhanced_simulation import simulate_enhanced
from cri.feature_study import EXTRA, expanded_features
from cri.modelling import FEATURES, make_pipeline, temporal_split
from cri.quality import clean, corrupt
from cri.simulation import SimulationConfig, validate

OBSERVED = [
    "features_adopted", "open_tickets", "resolved_tickets",
    "satisfaction_score", "onboarding_completion",
]


def study():
    truth = simulate_enhanced(SimulationConfig(seed=73))
    validate(truth)
    raw, rejected, quality = clean(corrupt(truth))
    if not rejected.empty:
        raise ValueError("Unresolved conflicts")
    frame = expanded_features(raw)
    train, valid, _ = temporal_split(frame)
    results = {}
    for name, extra in [
        ("original", []), ("historical", EXTRA), ("enhanced", EXTRA + OBSERVED),
    ]:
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
    return {"validation": results, "prevalence": float(valid.churn.mean()),
            "quality": quality, "validation_rows": len(valid)}


if __name__ == "__main__":
    print(json.dumps(study(), indent=2))
