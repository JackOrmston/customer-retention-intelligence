"""Development-only classifier comparison on the frozen enhanced scenario."""
import json

from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

from cri.enhanced_simulation import simulate_enhanced
from cri.feature_study import EXTRA, expanded_features
from cri.modelling import FEATURES, make_pipeline, temporal_split
from cri.quality import clean, corrupt
from cri.scenario_study import OBSERVED
from cri.simulation import SimulationConfig


def study():
    silver, rejected, _ = clean(corrupt(simulate_enhanced(SimulationConfig(seed=73))))
    if not rejected.empty:
        raise ValueError("Unresolved conflicts")
    train, valid, _ = temporal_split(expanded_features(silver))
    results = []
    for name, extra in [("original", []), ("enhanced", EXTRA + OBSERVED)]:
        candidates = {
            "logistic": LogisticRegression(max_iter=1000, C=.1),
            "forest": RandomForestClassifier(
                n_estimators=150, min_samples_leaf=40, random_state=42, n_jobs=1
            ),
            "boosting": HistGradientBoostingClassifier(
                max_iter=100, max_leaf_nodes=7, l2_regularization=2, random_state=42
            ),
        }
        for algorithm, estimator in candidates.items():
            model = make_pipeline(estimator)
            columns = model.named_steps["preprocessing"].transformers
            columns[0] = (columns[0][0], columns[0][1], columns[0][2] + extra)
            features = FEATURES + extra
            model.fit(train[features], train.churn)
            scores = model.predict_proba(valid[features])[:, 1]
            results.append({
                "features": name, "model": algorithm,
                "average_precision": float(average_precision_score(valid.churn, scores)),
                "roc_auc": float(roc_auc_score(valid.churn, scores)),
            })
    return sorted(results, key=lambda row: row["average_precision"], reverse=True)


if __name__ == "__main__":
    print(json.dumps(study(), indent=2))
