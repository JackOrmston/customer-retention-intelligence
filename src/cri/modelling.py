"""Chronological benchmarking with train-only preprocessing."""
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC = [
    "seats", "engagement", "engagement_change", "engagement_mean_3m",
    "tickets_3m", "failures_3m", "tenure_months", "contracted_mrr",
]
FEATURES = NUMERIC + ["plan"]


def temporal_split(frame: pd.DataFrame, horizon: int = 3):
    months = sorted(frame.month.unique())
    if len(months) < 18:
        raise ValueError("Require at least 18 observed feature months")
    validation = pd.Timestamp(months[int(len(months) * .6)])
    test = pd.Timestamp(months[int(len(months) * .8)])
    deadline = frame.month + pd.DateOffset(months=horizon)
    train = frame.loc[deadline < validation]
    valid = frame.loc[(frame.month >= validation) & (deadline < test)]
    holdout = frame.loc[frame.month >= test]
    if any(part.churn.nunique() != 2 for part in (train, valid, holdout)):
        raise ValueError("Each partition must contain both classes")
    return train, valid, holdout


def make_pipeline(estimator, extra_numeric=()):
    preprocessing = ColumnTransformer([
        ("numeric", Pipeline([
            ("impute", SimpleImputer(strategy="median", add_indicator=True)),
            ("scale", StandardScaler()),
        ]), NUMERIC + list(extra_numeric)),
        ("plan", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["plan"]),
    ])
    return Pipeline([("preprocessing", preprocessing), ("model", estimator)])


def evaluate(model, frame):
    probabilities = model.predict_proba(frame[FEATURES])[:, 1]
    return {
        "roc_auc": float(roc_auc_score(frame.churn, probabilities)),
        "average_precision": float(average_precision_score(frame.churn, probabilities)),
        "brier": float(brier_score_loss(frame.churn, probabilities)),
    }


def benchmark(frame: pd.DataFrame):
    train, valid, test = temporal_split(frame)
    candidates = {
        "dummy": DummyClassifier(strategy="prior"),
        "logistic": LogisticRegression(max_iter=1000),
        "forest": RandomForestClassifier(
            n_estimators=100, min_samples_leaf=20, random_state=42, n_jobs=1
        ),
        "boosting": HistGradientBoostingClassifier(
            max_iter=100, max_leaf_nodes=15, random_state=42
        ),
    }
    models = {}
    results = {}
    for name, estimator in candidates.items():
        model = make_pipeline(estimator)
        model.fit(train[FEATURES], train.churn)
        models[name] = model
        results[name] = evaluate(model, valid)
    winner = max(results, key=lambda name: results[name]["average_precision"])
    return {
        "validation": results, "selected": winner,
        "test": evaluate(models[winner], test),
        "rows": {"train": len(train), "validation": len(valid), "test": len(test)},
        "test_prevalence": float(test.churn.mean()),
    }, models[winner]
