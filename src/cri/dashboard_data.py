"""Seeded dashboard data and lazy, shared scoring caches."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
import streamlit as st

from cri.dashboard_metrics import commercial_metrics
from cri.dashboard_models import (
    EVALUATION_START,
    HORIZON,
    fit_reference,
    inference_features,
)
from cri.enhanced_simulation import simulate_enhanced
from cri.final_study import cleaned_population
from cri.quality import clean, corrupt
from cri.simulation import SimulationConfig
from cri.survival_study import fit_hazard, landmarks, survival_probabilities

DEMO_SEED = 97
DEV_SEED = 73
SURVIVAL_CUTOFF = pd.Timestamp("2025-01-01")


@dataclass(frozen=True)
class DashboardData:
    silver: pd.DataFrame
    metrics: pd.DataFrame
    quality: dict
    completeness: pd.DataFrame


def prepare_data() -> DashboardData:
    raw = corrupt(simulate_enhanced(SimulationConfig(seed=DEMO_SEED)))
    silver, _, report = clean(raw)
    completeness = pd.DataFrame({
        "Raw missing": raw.isna().sum(),
        "Clean missing": silver.isna().sum(),
        "Clean observed": silver.notna().sum(),
        "Clean completeness": silver.notna().mean(),
    }).rename_axis("Field").reset_index()
    return DashboardData(silver, commercial_metrics(silver), report, completeness)


load_business = st.cache_data(show_spinner="Preparing Forma’s synthetic ledger…")(prepare_data)


@st.cache_data(show_spinner=False)
def load_fit_population() -> pd.DataFrame:
    return cleaned_population(DEV_SEED)


@st.cache_resource(show_spinner="Fitting the reference model and sigmoid calibration…")
def load_reference():
    return fit_reference(load_fit_population())


@st.cache_resource(show_spinner="Fitting discrete-time survival hazards…")
def load_survival_model():
    # Reproduce the January cutoff used for the checked-in six-horizon evaluation.
    development = load_fit_population()
    known = development.loc[development.month.lt(SURVIVAL_CUTOFF)]
    return fit_hazard(landmarks(known), SURVIVAL_CUTOFF)


@st.cache_data(show_spinner=False)
def load_inference() -> pd.DataFrame:
    return inference_features(load_business().silver)


@st.cache_data(show_spinner="Scoring month-end customer snapshots…")
def load_risk_scores() -> pd.DataFrame:
    inference = load_inference()
    features = inference.loc[inference.month.ge(EVALUATION_START)]
    scores = features[["organisation_id", "month", "plan", "contracted_mrr"]].copy()
    scores["probability"] = load_reference().predict(features)
    return scores


def observed_outcomes(rows: pd.DataFrame, scores: pd.DataFrame) -> pd.Series:
    """Join outcomes after scoring, using unknown for incomplete follow-up."""
    events = rows.loc[rows.cancelled].set_index("organisation_id").month
    event = scores.organisation_id.map(events)
    deadline = scores.month + pd.DateOffset(months=HORIZON)
    observed = event.gt(scores.month) & event.le(deadline)
    return observed.astype("boolean").where(deadline.le(rows.month.max()))


@st.cache_data(show_spinner="Estimating survival across six horizons…")
def load_survival_curves() -> pd.DataFrame:
    inference = load_inference()
    latest = inference.loc[inference.month.eq(inference.month.max())]
    curves = survival_probabilities(load_survival_model(), latest)
    result = latest[["organisation_id", "plan"]].reset_index(drop=True)
    return result.join(pd.DataFrame(curves, columns=np.arange(1, curves.shape[1] + 1)))
