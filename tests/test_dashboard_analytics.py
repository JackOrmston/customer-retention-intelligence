import numpy as np
import pandas as pd
import pytest

from cri.dashboard_data import DEMO_SEED, load_survival_curves, observed_outcomes, prepare_data
from cri.dashboard_metrics import active_customers, cohort_retention, commercial_metrics
from cri.dashboard_models import development_labels, fit_reference, inference_features, prioritise
from cri.dashboard_research import comparison, experiment_registry, read_result, reliability
from cri.enhanced_simulation import simulate_enhanced
from cri.feature_study import expanded_features
from cri.final_benchmark import FINAL_SEEDS, development_windows
from cri.quality import clean, corrupt
from cri.simulation import SimulationConfig
from cri.survival_study import INPUTS


@pytest.fixture(scope="module")
def data():
    return prepare_data()


def test_movements_reconcile_and_quality_preserves_nulls(data):
    metrics = data.metrics
    pd.testing.assert_series_equal(
        metrics.opening_mrr + metrics.new_mrr - metrics.lost_mrr,
        metrics.mrr, check_names=False,
    )
    pd.testing.assert_series_equal(
        metrics.opening_customers + metrics.new_customers - metrics.cancellations,
        metrics.customers, check_names=False,
    )
    assert pd.isna(metrics.revenue_churn.iloc[0])
    open_months = metrics.loc[metrics.opening_mrr.gt(0)]
    np.testing.assert_allclose(open_months.revenue_churn + open_months.revenue_retention, 1)
    quality = data.quality
    assert quality["input_rows"] == (
        quality["output_rows"] + quality["duplicates_removed"] + quality["quarantined_rows"]
    )
    assert data.silver.active_users.eq(0).any()
    assert data.silver.active_users.isna().sum() == quality["missing_usage"]
    assert commercial_metrics(data.silver.iloc[:0]).empty


def test_same_month_cancels_and_extinct_cohorts():
    jan, feb = pd.to_datetime(["2025-01-01", "2025-02-01"])
    rows = pd.DataFrame([
        ("a", jan, "growth", 1, 50, False),
        ("b", jan, "growth", 1, 100, True),
        ("a", feb, "growth", 2, 50, True),
        ("c", feb, "starter", 1, 200, False),
    ], columns=["organisation_id", "month", "plan", "tenure_months", "contracted_mrr", "cancelled"])
    rows["active_users"] = 0
    metrics = commercial_metrics(rows).set_index("month")
    assert metrics.loc[jan, "customer_churn_rate"] == .5
    assert metrics.loc[jan, "new_mrr"] == 150
    assert metrics.loc[feb, "revenue_churn"] == 1
    assert metrics.loc[feb, "customer_retention"] == 0
    assert active_customers(rows, feb, ["growth"], (1, 36)).empty
    cohorts = cohort_retention(rows, feb, ["growth", "starter"])
    assert cohorts.loc[jan, 1] == .5
    assert cohorts.loc[jan, 2] == 0
    assert np.isnan(cohorts.loc[feb, 2])
    assert cohort_retention(rows, feb, []).empty


def test_point_in_time_inference_and_post_score_outcome_join(data):
    assert DEMO_SEED not in {*FINAL_SEEDS, 73}
    rows = data.silver
    full = inference_features(rows)
    month = pd.Timestamp("2025-09-01")
    truncated = inference_features(rows.loc[rows.month.le(month)])
    pd.testing.assert_frame_equal(full.loc[full.month.le(month)], truncated)
    assert set(full) == {"organisation_id", "month", *INPUTS}
    assert full.month.max() == rows.month.max()
    assert not full.loc[full.month.eq(month)].empty
    observed = observed_outcomes(rows, full)
    assert observed[full.month.eq(month)].notna().all()
    assert observed[full.month.eq(full.month.max())].isna().all()
    history = expanded_features(rows)
    attached = full.assign(outcome=observed).merge(history, on=["organisation_id", "month"])
    np.testing.assert_array_equal(attached.outcome.astype(int), attached.churn)
    assert inference_features(rows.iloc[:0]).empty


def test_frozen_fit_parity_calibration_and_explanation(data):
    development, _, _ = clean(corrupt(simulate_enhanced(SimulationConfig(seed=73))))
    train, calibration = development_labels(development)
    expected_train, _, expected_calibration = development_windows(expanded_features(development))
    pd.testing.assert_frame_equal(train, expected_train)
    pd.testing.assert_frame_equal(calibration, expected_calibration)
    reference = fit_reference(development)
    frozen = read_result("full_freeze")["candidates"]["logistic"]
    assert reference.model.named_steps["model"].C == frozen["parameters"]["C"]
    # Package builds and numerical libraries can yield minor optimiser differences.
    assert reference.calibrator.coef_[0, 0] == pytest.approx(frozen["sigmoid_slope"], abs=.015)
    assert reference.calibrator.intercept_[0] == pytest.approx(
        frozen["sigmoid_intercept"], abs=.035
    )
    features = inference_features(data.silver).tail(200)
    scores = reference.predict(features)
    assert np.all((scores > 0) & (scores < 1))
    assert reference.predict(features.iloc[:0]).size == 0
    raw_scores = reference.model.predict_proba(features[INPUTS])[:, 1]
    raw_logits = np.log(raw_scores / (1 - raw_scores))
    expected = 1 / (1 + np.exp(-(
        reference.calibrator.coef_[0, 0] * raw_logits + reference.calibrator.intercept_[0]
    )))
    np.testing.assert_allclose(scores, expected, atol=1e-12)
    base, impacts = reference.explain(features)
    np.testing.assert_allclose(base + impacts.sum(axis=1), raw_logits, atol=1e-12)


def test_quota_uses_months_and_stable_ties():
    frame = pd.DataFrame({
        "organisation_id": list("EDCBA") * 2,
        "month": [1] * 5 + [2] * 5,
        "probability": [.8, .7, .7, .8, .3] * 2,
        "contracted_mrr": [120] * 10,
    })
    ranked = prioritise(frame, 20)
    selected = ranked.loc[ranked.prioritised]
    assert selected.organisation_id.tolist() == ["B", "B"]
    assert selected.contracted_mrr.sum() == 240
    assert selected.weighted_mrr.sum() == pytest.approx(192)
    assert not prioritise(frame, 0).prioritised.any()
    assert prioritise(frame, 100).prioritised.all()
    assert prioritise(frame.iloc[:0], 20).empty
    with pytest.raises(ValueError, match="Capacity"):
        prioritise(frame, 101)


def test_research_evidence_has_correct_cohorts():
    full = read_result("full_benchmark")
    matched = read_result("foundation_benchmark")
    assert full["selection"] == "catboost"
    assert sum(row["rows"] for row in full["populations"]) == 18882
    assert [row["rows"] for row in matched["populations"]] == [512] * 5
    summary, per_seed = comparison(full)
    assert set(per_seed.Population) == {str(seed) for seed in FINAL_SEEDS}
    assert summary.iloc[0].Model == "Logistic regression"
    assert summary.iloc[0]["Average precision"] == pytest.approx(.1561, abs=.00005)
    assert reliability(full).rows.ge(50).all()
    assert [title.split()[0] for title, _ in experiment_registry()] == [
        f"EXP-{number:03d}" for number in range(1, 18)
    ]



def test_dashboard_forecasts_latest_active_organisations(data):
    latest = data.silver.month.max()
    expected = data.silver.loc[data.silver.month.eq(latest) & ~data.silver.cancelled]
    forecasts = load_survival_curves()
    assert set(forecasts.organisation_id) == set(expected.organisation_id)
    curves = forecasts[list(range(1, 7))].to_numpy()
    assert np.isfinite(curves).all()
    assert np.all((curves >= 0) & (curves <= 1))
    assert np.all(np.diff(curves, axis=1) <= 0)
