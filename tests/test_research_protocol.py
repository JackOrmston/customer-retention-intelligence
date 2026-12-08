import numpy as np
import pandas as pd
import pytest

from cri.feature_study import expanded_features
from cri.final_benchmark import FINAL_SEEDS, development_windows, matched_sample
from cri.research_metrics import paired_ap_intervals, probability_metrics
from cri.simulation import SimulationConfig, simulate
from cri.survival_study import INPUTS, fit_hazard, landmarks, person_period, survival_probabilities


def test_landmarks_share_labels_and_observable_features():
    raw = simulate(SimulationConfig(organisations=100, seed=29))
    # Include the enhanced simulator's observed columns without bringing in latent features.
    for feature in INPUTS:
        if feature not in raw:
            raw[feature] = 1
    data = landmarks(raw)
    fixed = expanded_features(raw)
    eligible = data.loc[data.follow_up >= 3].reset_index(drop=True)
    pd.testing.assert_frame_equal(eligible[INPUTS], fixed[INPUTS])
    np.testing.assert_array_equal(eligible.event & eligible.duration.le(3), fixed.churn)
    np.testing.assert_array_equal(
        data.loc[~data.event, "duration"], data.loc[~data.event, "follow_up"]
    )
    assert "duration" not in INPUTS and "event" not in INPUTS


def test_training_censors_at_cutoff_and_stops_at_first_event():
    data = pd.DataFrame({
        "organisation_id": ["A", "B", "C"],
        "month": pd.to_datetime(["2024-01-01", "2024-01-01", "2024-02-01"]),
        "duration": [1, 2, 0],
        "event": [True, True, False],
    })
    expanded = person_period(data, pd.Timestamp("2024-03-01"))
    assert expanded[["organisation_id", "step", "outcome"]].values.tolist() == [
        ["A", "1", 1], ["B", "1", 0],
    ]


def test_survival_curve_is_monotone():
    from cri.enhanced_simulation import simulate_enhanced

    data = landmarks(simulate_enhanced(SimulationConfig(organisations=150, seed=29)))
    model = fit_hazard(data, pd.Timestamp("2025-01-01"))
    curves = survival_probabilities(model, data.head(30))
    assert curves.shape == (30, 6)
    assert np.all((curves > 0) & (curves < 1))
    assert np.all(np.diff(curves, axis=1) < 0)


def test_development_windows_are_embargoed_and_final_seeds_fresh():
    frame = pd.DataFrame({"month": pd.date_range("2023-01-01", periods=33, freq="MS")})
    train, validation, calibration = development_windows(frame)
    horizon = pd.DateOffset(months=3)
    assert train.month.max() + horizon < validation.month.min()
    assert validation.month.max() + horizon < calibration.month.min()
    assert calibration.month.max() + horizon < pd.Timestamp("2025-07-01")
    assert not set(FINAL_SEEDS) & {42, 73, 101, 202, 303}
    assert matched_sample(frame, 5).equals(matched_sample(frame, 5))


def test_outreach_uses_monthly_quotas_and_paired_intervals():
    frame = pd.DataFrame({
        "organisation_id": list("ABCDE") * 2, "month": [1] * 5 + [2] * 5,
        "churn": [1, 1, 0, 0, 0, 1, 0, 1, 0, 0], "contracted_mrr": [20] * 10,
    })
    scores = np.tile([.9, .3, .2, .1, .1], 2)
    result = probability_metrics(frame, scores)
    assert result["outreach_rows"] == 2
    assert result["outreach_precision"] == 1
    assert result["outreach_lift"] == pytest.approx(2.5)
    summary = paired_ap_intervals(
        [(frame, {"logistic": scores, "same": scores})], replicates=30,
    )
    assert summary["same"]["difference_vs_logistic_ci95"] == [0, 0]
