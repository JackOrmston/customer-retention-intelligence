"""Compare boosting libraries without reusing independent test populations."""
import json

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from xgboost import XGBClassifier

from cri.feature_study import EXTRA
from cri.final_study import population
from cri.modelling import FEATURES, make_pipeline
from cri.scenario_study import OBSERVED


def study():
    dev = population(73)
    months = sorted(dev.month.unique())
    deadline = dev.month + pd.DateOffset(months=3)
    results = []
    for name, extra in [("original", []), ("enhanced", EXTRA + OBSERVED)]:
        for algorithm in ["logistic", "xgboost", "catboost", "lightgbm"]:
            ap, auc = [], []
            for index in [12, 18]:
                start = pd.Timestamp(months[index])
                end = pd.Timestamp(months[index + 3])
                train = dev.loc[deadline < start]
                valid = dev.loc[(dev.month >= start) & (dev.month <= end)]
                if algorithm == "logistic":
                    estimator = LogisticRegression(C=.001, max_iter=1000)
                elif algorithm == "xgboost":
                    estimator = XGBClassifier(
                        n_estimators=150, max_depth=3, learning_rate=.03,
                        min_child_weight=10, reg_lambda=5, n_jobs=1, random_state=42,
                    )
                elif algorithm == "lightgbm":
                    estimator = LGBMClassifier(
                        n_estimators=150, num_leaves=7, learning_rate=.03,
                        min_child_samples=40, reg_lambda=5, n_jobs=1,
                        random_state=42, verbosity=-1,
                    )
                else:
                    estimator = CatBoostClassifier(
                        iterations=150, depth=4, learning_rate=.03, l2_leaf_reg=5,
                        thread_count=1, random_seed=42, verbose=False,
                        allow_writing_files=False,
                    )
                model = make_pipeline(estimator)
                columns = model.named_steps["preprocessing"].transformers
                columns[0] = (columns[0][0], columns[0][1], columns[0][2] + extra)
                features = FEATURES + extra
                model.fit(train[features], train.churn)
                scores = model.predict_proba(valid[features])[:, 1]
                ap.append(average_precision_score(valid.churn, scores))
                auc.append(roc_auc_score(valid.churn, scores))
            results.append({"model": algorithm, "features": name,
                            "mean_ap": float(np.mean(ap)), "mean_auc": float(np.mean(auc))})
    return sorted(results, key=lambda row: row["mean_ap"], reverse=True)


if __name__ == "__main__":
    print(json.dumps(study(), indent=2))
