"""Additional development experiments; independent evaluation remains reserved."""
import json

import numpy as np
import optuna
import pandas as pd
import shap
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score

from cri.feature_study import EXTRA
from cri.final_study import fit_model, metrics, population
from cri.modelling import FEATURES, make_pipeline
from cri.scenario_study import OBSERVED


def conformal_diagnostics(labels: np.ndarray, sets: np.ndarray) -> dict:
    """Describe observed coverage and set sizes, including rare-class coverage."""
    covered = sets[np.arange(len(labels)), labels]
    sizes = sets.sum(axis=1)
    return {
        "coverage": float(covered.mean()),
        "mean_set_size": float(sizes.mean()),
        "empty_rate": float((sizes == 0).mean()),
        "singleton_rate": float((sizes == 1).mean()),
        "ambiguous_rate": float((sizes == 2).mean()),
        "by_class": {
            str(label): {"rows": int(mask.sum()), "coverage": float(covered[mask].mean())}
            for label in (0, 1) if (mask := labels == label).any()
        },
    }


def study():
    dev = population(73)
    months = sorted(dev.month.unique())
    deadline = dev.month + pd.DateOffset(months=3)
    extra = EXTRA + OBSERVED
    features = FEATURES + extra

    def objective(trial):
        strength = trial.suggest_float("C", .0001, 1, log=True)
        values = []
        for index in [12, 18]:
            start = pd.Timestamp(months[index])
            end = pd.Timestamp(months[index + 3])
            train = dev.loc[deadline < start]
            valid = dev.loc[dev.month.between(start, end)]
            model, _ = fit_model(train, extra, strength)
            values.append(average_precision_score(
                valid.churn, model.predict_proba(valid[features])[:, 1]
            ))
        return float(np.mean(values))

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    search = optuna.create_study(direction="maximize",
                                 sampler=optuna.samplers.TPESampler(seed=42))
    search.optimize(objective, n_trials=20)
    # Separate base training, meta training and conformal calibration windows.
    start = pd.Timestamp(months[18])
    meta_start = pd.Timestamp(months[22])
    cal_start = pd.Timestamp(months[26])
    train = dev.loc[deadline < start]
    meta = dev.loc[(dev.month >= start) & (deadline < meta_start)]
    cal = dev.loc[(dev.month >= meta_start) & (deadline < cal_start)]
    test = dev.loc[dev.month >= cal_start]
    linear, _ = fit_model(train, extra, search.best_params["C"])
    tree = make_pipeline(LGBMClassifier(n_estimators=100, num_leaves=7,
                                        verbosity=-1, n_jobs=1, random_state=42))
    columns = tree.named_steps["preprocessing"].transformers
    columns[0] = (columns[0][0], columns[0][1], columns[0][2] + extra)
    tree.fit(train[features], train.churn)

    def base(frame):
        return np.column_stack([m.predict_proba(frame[features])[:, 1]
                                for m in [linear, tree]])

    stack = LogisticRegression(C=.1).fit(base(meta), meta.churn)
    scores = stack.predict_proba(base(test))[:, 1]
    cal_scores = stack.predict_proba(base(cal))
    nonconformity = 1 - cal_scores[np.arange(len(cal)), cal.churn.to_numpy()]
    rank = int(np.ceil((len(cal) + 1) * .9))
    threshold = float(np.sort(nonconformity)[rank - 1]) if rank <= len(cal) else 1.
    probabilities = stack.predict_proba(base(test))
    sets = 1 - probabilities <= threshold
    diagnostics = conformal_diagnostics(test.churn.to_numpy(), sets)
    prep = linear.named_steps["preprocessing"]
    background = prep.transform(train[features].sample(n=min(500, len(train)), random_state=42))
    explain = shap.LinearExplainer(linear.named_steps["model"], background)
    names = prep.get_feature_names_out()
    observations = []
    by_month = {}
    residuals = []
    # Sample across the test window instead of selecting the first organisations in key order.
    for month, group in test.groupby("month"):
        sample = group[features].sample(n=min(200, len(group)), random_state=42)
        explanation = explain(prep.transform(sample))
        observations.append(explanation.values)
        importance = np.abs(explanation.values).mean(axis=0)
        by_month[str(month.date())] = [str(name) for name in names[np.argsort(-importance)[:5]]]
        reconstructed = explanation.base_values + explanation.values.sum(axis=1)
        residuals.append(np.abs(reconstructed - linear.decision_function(sample)).max())
    values = np.concatenate(observations)
    importance = dict(zip(names, np.abs(values).mean(axis=0).tolist()))
    return {
        "optuna": {"params": search.best_params, "cv_ap": search.best_value},
        "stack": metrics(test.churn, scores),
        "linear": metrics(test.churn, base(test)[:, 0]),
        "conformal": {**diagnostics, "nominal": .9, "calibration_rows": len(cal),
                      "threshold": threshold, "note": "Temporal dependence limits guarantees"},
        "shap_diagnostics": {
            "rows": len(values), "max_log_odds_residual": float(max(residuals)),
            "top_five_by_month": by_month,
        },
        "shap_mean_absolute": importance,
    }


if __name__ == "__main__":
    print(json.dumps(study(), indent=2))
