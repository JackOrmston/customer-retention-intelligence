"""Lightweight point-in-time inference, calibration and exact linear attributions."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from cri.feature_study import trailing_features
from cri.features import build_features, monthly_features
from cri.modelling import make_pipeline
from cri.survival_study import EXTRA_FEATURES, INPUTS

HORIZON = 3
FIT_CUTOFF = pd.Timestamp("2024-07-01")
CALIBRATION_START = pd.Timestamp("2025-01-01")
CALIBRATION_END = pd.Timestamp("2025-03-01")
EVALUATION_START = pd.Timestamp("2025-07-01")
REFERENCE_C = 0.00033615658217943465


def feature_history(rows: pd.DataFrame) -> pd.DataFrame:
    """Use only current and earlier measurements, including for latest snapshots."""
    return monthly_features(trailing_features(rows))


def inference_features(rows: pd.DataFrame) -> pd.DataFrame:
    """Keep active landmarks and an explicit allowlist without outcome columns."""
    history = feature_history(rows)
    return history.loc[~history.cancelled, ["organisation_id", "month", *INPUTS]].copy()


def development_labels(rows: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    labelled = build_features(trailing_features(rows), horizon=HORIZON)
    return (
        labelled.loc[labelled.month + pd.DateOffset(months=HORIZON) < FIT_CUTOFF],
        labelled.loc[labelled.month.between(CALIBRATION_START, CALIBRATION_END)],
    )


def calibration_input(raw_probability: np.ndarray) -> np.ndarray:
    return logit(np.clip(raw_probability, 1e-6, 1 - 1e-6)).reshape(-1, 1)


@dataclass(frozen=True)
class ChurnReference:
    model: Pipeline
    calibrator: LogisticRegression
    background: np.ndarray

    def predict(self, features: pd.DataFrame) -> np.ndarray:
        if features.empty:
            return np.empty(0)
        raw = self.model.predict_proba(features[INPUTS])[:, 1]
        return self.calibrator.predict_proba(calibration_input(raw))[:, 1]

    def explain(self, features: pd.DataFrame) -> tuple[float, pd.DataFrame]:
        """Interventional linear SHAP in model-input space on raw log odds."""
        preprocessing = self.model.named_steps["preprocessing"]
        model = self.model.named_steps["model"]
        coefficients = model.coef_[0]
        baseline = float(model.intercept_[0] + self.background @ coefficients)
        names = preprocessing.get_feature_names_out()
        contributions = (preprocessing.transform(features[INPUTS]) - self.background)
        return baseline, pd.DataFrame(contributions * coefficients, columns=names)


def fit_reference(rows: pd.DataFrame) -> ChurnReference:
    train, calibration = development_labels(rows)
    model = make_pipeline(
        LogisticRegression(C=REFERENCE_C, max_iter=1000), EXTRA_FEATURES
    ).fit(train[INPUTS], train.churn)
    raw = model.predict_proba(calibration[INPUTS])[:, 1]
    sigmoid = LogisticRegression(C=1000, max_iter=1000).fit(
        calibration_input(raw), calibration.churn
    )
    background = model.named_steps["preprocessing"].transform(train[INPUTS]).mean(axis=0)
    return ChurnReference(model, sigmoid, background)


def prioritise(scores: pd.DataFrame, capacity: int) -> pd.DataFrame:
    """Allocate whole slots per month, breaking probability ties by organisation ID."""
    if not 0 <= capacity <= 100:
        raise ValueError("Capacity must be between 0 and 100 percent")
    ranked = scores.sort_values(
        ["month", "probability", "organisation_id"], ascending=[True, False, True]
    ).copy()
    groups = ranked.groupby("month")
    ranked["rank"] = groups.cumcount() + 1
    ranked["prioritised"] = ranked["rank"].le(
        groups.organisation_id.transform("size") * capacity // 100
    )
    ranked["weighted_mrr"] = ranked.contracted_mrr * ranked.probability
    return ranked
